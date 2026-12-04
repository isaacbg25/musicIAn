import copy
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import csv
import pickle   
from notes.image_dimensions import IMAGE_FEATURES, IMAGE_HEIGHT, IMAGE_WIDTH
from notes.preprocessing import remove_staff_lines

RETRAINED_MODEL_PATH = Path(__file__).resolve().with_name("rhythm_net_retrained.pkl")

random.seed(0)
np.random.seed(0)
plt.rcParams["figure.figsize"] = (6, 4)



#the activation function
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_prime(z):
    return sigmoid(z) * (1 - sigmoid(z))

# the class representing a fully connected NN
class Network:

    def __init__(self, sizes):
        self.num_layers = len(sizes)
        self.sizes = sizes
        # TODO: self.biases = a list with one array of shape (sizes[i], 1)
        #       for each i in range(1, self.num_layers)
        self.biases = []
        for i in range(1, self.num_layers):
            self.biases.append(np.random.randn(self.sizes[i],1))
        # TODO: self.weights = a list with one array of shape (sizes[i], sizes[i - 1])
        #       for each i in range(1, self.num_layers)
        self.weights=[]
        for i in range(1, self.num_layers):
            self.weights.append(np.random.randn(self.sizes[i],self.sizes[i-1]))
        # Hint: start from an empty list and append one array per i (one loop per list,
        #       biases first). np.random.randn(rows, columns) returns standard normal numbers.

    def feedforward(self, a):
        """Return network outputs for one or more column-stacked input vectors."""
        # TODO: for each i in range(len(self.weights)):
        #           a = sigmoid(self.weights[i] @ a + self.biases[i])
        # Note: self.weights[0] belongs to layer 1, the first layer after the input.
        for i in range(len(self.weights)):
            a=sigmoid(self.weights[i]@a+self.biases[i])
        return a

    # ------------------------------------------------------------------
    # PROVIDED: no need to modify the methods below. They compute the
    # gradient of the cost with backpropagation (Nielsen ch. 2) and apply
    # one gradient-descent step. They work on a whole mini-batch at once:
    # the inputs of the mini-batch are stacked as the columns of a matrix.
    # ------------------------------------------------------------------
    def backprop(self, X, Y):
        """Gradient of the cost summed over the columns of X (inputs) and Y (targets)."""
        L = len(self.weights)                  # number of layers with weights
        # Forward pass: keep the weighted inputs z and the activations of every layer.
        activations = [X]
        zs = []
        for i in range(L):
            z = self.weights[i] @ activations[i] + self.biases[i]
            zs.append(z)
            activations.append(sigmoid(z))
        # Backward pass, from the last layer (i = L - 1) to the first (i = 0).
        nabla_b = []
        nabla_w = []
        for i in range(L):
            nabla_b.append(np.zeros(self.biases[i].shape))
            nabla_w.append(np.zeros(self.weights[i].shape))
        delta = (activations[L] - Y) * sigmoid_prime(zs[L - 1])
        for i in range(L - 1, -1, -1):
            nabla_b[i] = delta.sum(axis=1, keepdims=True)
            nabla_w[i] = delta @ activations[i].T
            if i > 0:
                delta = (self.weights[i].T @ delta) * sigmoid_prime(zs[i - 1])
        return nabla_b, nabla_w

    def cost(self, data, l2_lambda=0.0):
        """Return mean squared-error cost plus an L2 penalty on the weights."""
        if l2_lambda < 0:
            raise ValueError("l2_lambda must be non-negative")
        if not data:
            raise ValueError("data must contain at least one sample")

        xs, targets = zip(*data)
        outputs = self.feedforward(np.hstack(xs))
        target_matrix = np.hstack(targets)
        data_cost = np.sum((outputs - target_matrix) ** 2) / (2 * len(data))
        weight_squared_sum = sum(np.sum(weight ** 2) for weight in self.weights)
        regularization_cost = l2_lambda * weight_squared_sum / (2 * len(data))
        return float(data_cost + regularization_cost)

    def update_mini_batch(self, mini_batch, eta, l2_lambda=0.0, n_training=None):
        """Apply one gradient step with L2 regularization on the weights."""
        if l2_lambda < 0:
            raise ValueError("l2_lambda must be non-negative")
        if not mini_batch:
            raise ValueError("mini_batch must contain at least one sample")
        if n_training is None:
            n_training = len(mini_batch)
        if n_training <= 0:
            raise ValueError("n_training must be positive")

        xs = []
        ys = []
        for x, y in mini_batch:
            xs.append(x)
            ys.append(y)
        X = np.hstack(xs)
        Y = np.hstack(ys)
        nabla_b, nabla_w = self.backprop(X, Y)
        m = len(mini_batch)
        for i in range(len(self.weights)):
            self.weights[i] = (
                (1 - eta * l2_lambda / n_training) * self.weights[i]
                - (eta / m) * nabla_w[i]
            )
            self.biases[i] = self.biases[i] - (eta / m) * nabla_b[i]

    def evaluate(self, data):
        """Number of (x, label) pairs for which the most active output neuron is the label."""
        xs = []
        labels = []
        for x, label in data:
            xs.append(x)
            labels.append(label)
        outputs = self.feedforward(np.hstack(xs))
        predictions = np.argmax(outputs, axis=0)        # most active neuron of each column
        return int(np.sum(predictions == np.array(labels)))
    def predict(self, data):
         xs = []
         for x in data:
            xs.append(x)
         outputs = self.feedforward(np.hstack(xs))
         predictions = np.argmax(outputs, axis=0)        # most active neuron of each column
         return predictions
    

_base_rhythm_net: Network | None = None
_base_retrain_random_state = None


#we add stochastic gradient descent to the class network
def SGD(self, training_data, epochs, mini_batch_size, eta, validation_data=None, verbose=True, l2_lambda=0.0):
    """Train with mini-batch SGD and optional L2 regularization."""
    if l2_lambda < 0:
        raise ValueError("l2_lambda must be non-negative")
    history = []
    n = len(training_data)
    for j in range(epochs):
        # TODO 1: shuffle training_data in place with random.shuffle
        random.shuffle(training_data)
        # TODO 2: for k in range(0, n, mini_batch_size):
        #             mini_batch = training_data[k:k + mini_batch_size]
        #             self.update_mini_batch(mini_batch, eta)
        for k in range(0,n,mini_batch_size):
            mini_batch = training_data[k:k+mini_batch_size]
            self.update_mini_batch(mini_batch, eta, l2_lambda, n)
        if validation_data:
            acc = self.evaluate(validation_data) / len(validation_data)
            history.append(acc)
            if verbose:
                print(f"epoch {j}: validation accuracy {acc:.4f}")
    return history

Network.SGD = SGD

def one_hot(j,d):
    e = np.zeros((4, 1))
    idx = d[j]
    e[idx] = 1.0
    return e


def _balance_classes(data, n_classes=4):
    """Undersample each class to match the size of the smallest class."""
    by_class = {class_id: [] for class_id in range(n_classes)}
    for sample in data:
        _, target = sample
        class_id = int(target) if np.isscalar(target) else int(np.argmax(target))
        by_class[class_id].append(sample)

    counts = {class_id: len(samples) for class_id, samples in by_class.items()}
    n_per_class = min(counts.values())
    if n_per_class == 0:
        missing = [class_id for class_id, count in counts.items() if count == 0]
        raise ValueError(
            f"Cannot balance dataset: no samples for rhythm class(es) {missing}; "
            f"class counts are {counts}."
        )

    balanced_data = [
        sample
        for class_samples in by_class.values()
        for sample in random.sample(class_samples, n_per_class)
    ]
    random.shuffle(balanced_data)
    return balanced_data


#----example to reasure the labeling:
# 200_image = x_train[200].reshape(28, 28)
# plt.imshow(zero_image, cmap="gray")
# plt.show()
# print(y_train[200])

def train_models(n_in=IMAGE_FEATURES,n_hidden_layers_r=30, n_out_r=4, r_epochs=10, r_mini_batch_size=10, r_eta=3.0,rhythm=True,note=True,l2_lambda=0.0):
    """train the model, r means rhythm and no means note"""
    global _base_rhythm_net, _base_retrain_random_state

    # reed and organize the datasets
    directories=["training_dataset", "validation_dataset", "test_dataset"] # Where the dataset is
    names=["x_train", "x_val", "x_test"] 
    namesy = ["y_train", "y_val", "y_test"]
    dataset ={}
    labels={}

    for i in range(3):
        csv_path= Path(__file__).resolve().parent.parent / "notes" / directories[i] / "labels.csv"
        with csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            entries = list(reader)   
        dataset_dir= Path(__file__).resolve().parent.parent / "notes" / directories[i] 
        image_files = [dataset_dir / entry["file"] for entry in entries]
        print(f'searching {directories[i]} images in path:',dataset_dir)
        rows= []
        for file in image_files:
            image = Image.open(file).convert("L")
            pixels =np.asarray(image) #dremove_staff_line(np.asarray(image))
            pixels = 1.0 - pixels / 255.0 # inversion and normalization
            row = pixels.reshape(-1)
            rows.append(row)
        name=names[i]
        dataset[name]=np.array(rows)

        
        labelss = []     
        for j in range(len(entries)):
            label=[entries[j]["note1"], entries[j]["note2"], entries[j]["rhythm"]]
            labelss.append(label)
        namey=namesy[i]
        labels[namey]=np.array(labelss)
        


    x_train=dataset["x_train"]
    x_val=dataset["x_val"]
    x_test=dataset["x_test"]
    if x_train.shape[1] != n_in:
        raise ValueError(
            f"Training images contain {x_train.shape[1]} pixels, but n_in={n_in}; "
            "regenerate the datasets using the current image dimensions."
        )

    y_train=labels["y_train"]
    y_val=labels["y_val"]
    y_test=labels["y_test"] 

    print('training dataset shape (one row per image):', x_train.shape, y_train.shape)
    print('validation dataset shape (one row per image):', x_val.shape, y_val.shape)
    print('test dataset shape (one row per image):', x_test.shape, y_test.shape)
#---------------------traininging rithms---------------------------------

    y_train=labels["y_train"][:,2]
    y_val=labels["y_val"][:,2]
    y_test=labels["y_test"][:,2]

    d_rhythm = {"minim":0, "crochet" : 1, "quaver":2, "double-quaver":3} # translation one hot - strings

    # Put the data in Nielsen's format: lists of pairs (image, target).
    # Training inputs have one column per image and 4-way one-hot rhythm targets.

    training_data = []
    for i in range(len(x_train)):
        training_data.append((x_train[i].reshape(IMAGE_FEATURES, 1), one_hot(y_train[i],d_rhythm)))
    validation_data = []
    for i in range(len(x_val)):
        validation_data.append((x_val[i].reshape(IMAGE_FEATURES, 1), int(d_rhythm[y_val[i]])))
    test_data = []
    for i in range(len(x_test)):
        test_data.append((x_test[i].reshape(IMAGE_FEATURES, 1), int(d_rhythm[y_test[i]])))
    print("images per training, validation, testing:", len(training_data), len(validation_data), len(test_data))

    training_data = _balance_classes(training_data)
    validation_data = _balance_classes(validation_data)
    test_data = _balance_classes(test_data)
    print(
        "balanced images per class (training, validation, testing):",
        len(training_data) // 4,
        len(validation_data) // 4,
        len(test_data) // 4,
    )

    # now we can train the network:
    layers=[n_in]
    for i in n_hidden_layers_r:
        layers.append(i)
    layers.append(n_out_r)
    rhythm_net = Network(layers)
    hist_30=rhythm_net.SGD(
        training_data,
        r_epochs,
        r_mini_batch_size,
        r_eta,
        validation_data=validation_data,
        l2_lambda=l2_lambda)
    
    epochs = range(1, len(hist_30) + 1)
    fig=plt.figure(1,(7,5))
    plt.plot(epochs, hist_30, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig("accuracy_vs_epoch.png")
    plt.close(fig)

    # test accuracy
    test_accuracy=rhythm_net.evaluate(test_data)/len(test_data)
    print("test accuracy:", test_accuracy)
    model_path = Path(__file__).resolve().with_name("rhythm_net.pkl")
    with model_path.open("wb") as file:
        pickle.dump(rhythm_net, file)
    _base_rhythm_net = copy.deepcopy(rhythm_net)
    _base_retrain_random_state = random.getstate()
    
    from itertools import product

    single_notes = list(dict.fromkeys(labels["y_train"][:, 0]))
    notes_names = {index: note for index, note in enumerate(single_notes)}
    pair_start = len(notes_names)
    notes_names.update({pair_start + index: f"{note1}+{note2}" for index, (note1, note2) in enumerate(product(single_notes, repeat=2))})
    d_notes = {name: index for index, name in notes_names.items()}
    
    return rhythm_net, test_accuracy
    
#----------------doing predictions------------------------------------------

def retrain(
    rhythm_net=None,
    data_dir=None,
    epochs=10,
    mini_batch_size=10,
    eta=0.1,
    l2_lambda=100.0,
    only_rhythm=False,
    output_path=None,
):
    """Train a fresh retrained copy of the base rhythm network.

    Repeated calls start from the same model returned by the latest
    train_models() call, rather than from a previous retrained copy.
    If no base model is registered yet, an explicitly passed model is used
    to initialize it.
    Set only_rhythm=True to also accept filenames labeled only with a rhythm,
    optionally followed by the image number (for example, crochet_11.png).
    The retrained model is saved separately from the original training model.
    """
    global _base_rhythm_net, _base_retrain_random_state

    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if mini_batch_size <= 0:
        raise ValueError("mini_batch_size must be positive")
    if eta <= 0:
        raise ValueError("eta must be positive")
    if l2_lambda < 0:
        raise ValueError("l2_lambda must be non-negative")
    if _base_rhythm_net is None and rhythm_net is not None:
        _base_rhythm_net = copy.deepcopy(rhythm_net)
        _base_retrain_random_state = random.getstate()
    if _base_rhythm_net is None:
        raise ValueError(
            "No base rhythm model. Call train_models() first or pass a model."
        )
    rhythm_net = copy.deepcopy(_base_rhythm_net)

    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "notes" / "retraining_mix_dataset"
    else:
        data_dir = Path(data_dir)

    image_paths = sorted(data_dir.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No labeled PNG images found in {data_dir}")

    rhythm_ids = {"minim": 0, "crochet": 1, "quaver": 2, "double-quaver": 3}
    training_data = []
    for image_path in image_paths:
        parts = image_path.stem.split("_")
        rhythm_positions = [
            index for index, part in enumerate(parts) if part in rhythm_ids
        ]
        has_note_labels = (
            len(rhythm_positions) == 1 and rhythm_positions[0] in (1, 2)
        )
        has_only_rhythm_label = (
            only_rhythm
            and len(rhythm_positions) == 1
            and rhythm_positions[0] == 0
            and (
                len(parts) == 1
                or (len(parts) == 2 and parts[1].isdigit())
            )
        )
        if not (has_note_labels or has_only_rhythm_label):
            expected = (
                "one or two note labels followed by a rhythm, or a rhythm-only "
                "label"
                if only_rhythm
                else "one or two note labels followed by a rhythm"
            )
            print(f"Expected {expected} in {image_path.name}")
            continue

        rhythm_label = parts[rhythm_positions[0]]
        with Image.open(image_path) as source_image:
            image = source_image.convert("L")
        scale = min(
            IMAGE_WIDTH / image.width,
            IMAGE_HEIGHT / image.height,
        )
        resized_size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        resized_image = image.resize(resized_size, Image.Resampling.LANCZOS)
        formatted_image = Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), color=255)
        paste_position = (
            (IMAGE_WIDTH - resized_image.width) // 2,
            (IMAGE_HEIGHT - resized_image.height) // 2,
        )
        formatted_image.paste(resized_image, paste_position)
        pixels = 1.0 - np.asarray(formatted_image) / 255.0
        training_data.append(
            (pixels.reshape(-1, 1), one_hot(rhythm_label, rhythm_ids))
        )

    if not training_data:
        raise ValueError(f"No usable rhythm-labeled PNG images found in {data_dir}")

    input_sizes = {sample[0].shape[0] for sample in training_data}
    if input_sizes != {rhythm_net.sizes[0]}:
        raise ValueError(
            f"Retraining images contain pixel counts {sorted(input_sizes)}, "
            f"but the saved model expects {rhythm_net.sizes[0]}"
        )
    if rhythm_net.sizes[-1] != len(rhythm_ids):
        raise ValueError(
            f"Model has {rhythm_net.sizes[-1]} outputs, "
            f"but {len(rhythm_ids)} rhythm classes are expected"
        )

    random_state = random.getstate()
    random.setstate(_base_retrain_random_state)
    try:
        rhythm_net.SGD(
            training_data,
            epochs,
            mini_batch_size,
            eta,
            l2_lambda=l2_lambda,
        )
    finally:
        random.setstate(random_state)
    if output_path is None:
        output_path = RETRAINED_MODEL_PATH
    else:
        output_path = Path(output_path)
    with output_path.open("wb") as model_file:
        pickle.dump(rhythm_net, model_file)
    return rhythm_net


def prediction(rhythm=True, note=True, model_path=None):
    """Predict using the retrained rhythm model by default."""
    if model_path is None:
        model_path = RETRAINED_MODEL_PATH
    else:
        model_path = Path(model_path)
    with model_path.open("rb") as file:
        rhythm_net = pickle.load(file)

    # dictionaries rhythms string to number for hot encodding and inverse
    d_rhythm = {"minim": 0, "crochet": 1, "quaver": 2, "double-quaver": 3}
    rhythm_names = {index: name for name, index in d_rhythm.items()}

    # load images to predict and preprocess 
    image_dir=Path(__file__).parent.parent.resolve()/"retall"/"segmented_notes"
    rows=[]
    for image_path in sorted(image_dir.glob("*.png")):
        image = Image.open(image_path).convert("L")
        pixels = np.asarray(image)#remove_staff_lines(np.asarray(image))
        pixels = 1.0 - pixels / 255.0 # inversion and normalization
        row = pixels.reshape(-1)
        rows.append(row)
    x_predict= np.array(rows)
    predict = []
    for i in range(len(x_predict)):
        if x_predict[i].size != rhythm_net.sizes[0]:
            raise ValueError(
                f"Prediction image has {x_predict[i].size} pixels, but the loaded model "
                f"expects {rhythm_net.sizes[0]}; retrain the model for the current image dimensions."
            )
        predict.append(x_predict[i].reshape(rhythm_net.sizes[0], 1))
    #rhythm prediction
    if rhythm==True:
        input_batch = np.hstack(predict)
        output_scores = rhythm_net.feedforward(input_batch).T
        indices = np.argmax(output_scores, axis=1)
        rhythms = [rhythm_names[int(index)] for index in indices]
        class_probabilities = output_scores.tolist()
        print("rhythms:", rhythms)
        print("rhythm output scores (sigmoid activations):", class_probabilities)
        return
    else:
        pass
    #note prediction
    if note == True:
        indices = net_notes.predict(predict)
        notes = [notes_names[int(index)] for index in indices]
        return print("notes:",notes)
    else:
        pass

def handwritten_accuracy(
    rhythm=True,
    note=False,
    data_dir=None,
    show_misclassified=False,
    model_path=None,
):
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "notes" / "handwritten_test_dataset"
    else:
        data_dir = Path(data_dir)

    image_paths = sorted(data_dir.glob("*.png"))

    if not image_paths:
        raise ValueError(f"No labeled PNG images found in {data_dir}")

    rhythm_ids = {"minim": 0, "crochet": 1, "quaver": 2, "double-quaver": 3}
    rhythm_names = {index: name for name, index in rhythm_ids.items()}
    test_data = []
    image_data = []
    for image_path in image_paths:
        parts = image_path.stem.split("_")
        rhythm_positions = [
            index for index, part in enumerate(parts) if part in rhythm_ids
        ]
        has_note_labels = (
            len(rhythm_positions) == 1 and rhythm_positions[0] in (1, 2)
        )
        has_only_rhythm_label = (
            len(rhythm_positions) == 1
            and rhythm_positions[0] == 0
            and (
                len(parts) == 1
                or (len(parts) == 2 and parts[1].isdigit())
            )
        )
        if not (has_note_labels or has_only_rhythm_label):
            print(
                f"Expected one or two note labels followed by a rhythm, or a "
                f"rhythm-only label in "
                f"{image_path.name}"
            )
        else:
            image = Image.open(image_path).convert("L")
            image_pixels = np.asarray(image)
            pixels = 1.0 - image_pixels / 255.0
            test_data.append(
                (pixels.reshape(-1, 1), rhythm_ids[parts[rhythm_positions[0]]])
            )
            image_data.append((image_path, image_pixels))
    if model_path is None:
        model_path = Path(__file__).resolve().with_name("rhythm_net.pkl")
    else:
        model_path = Path(model_path)
    with model_path.open("rb") as model_file:
        rhythm_net = pickle.load(model_file)

    input_sizes = {sample[0].shape[0] for sample in test_data}
    if input_sizes != {rhythm_net.sizes[0]}:
        raise ValueError(
            f"Retraining images contain pixel counts {sorted(input_sizes)}, "
            f"but the saved model expects {rhythm_net.sizes[0]}"
        )
    if rhythm_net.sizes[-1] != len(rhythm_ids):
        raise ValueError(
            f"Saved model has {rhythm_net.sizes[-1]} outputs, "
            f"but {len(rhythm_ids)} rhythm classes are expected")
    test_accuracy = rhythm_net.evaluate(test_data) / len(test_data)
    print("real images accuracy:", test_accuracy)

    if show_misclassified:
        predictions = np.argmax(
            rhythm_net.feedforward(np.hstack([sample[0] for sample in test_data])),
            axis=0,
        )
        failed_indices = [
            index
            for index, ((_, expected), predicted) in enumerate(
                zip(test_data, predictions)
            )
            if expected != predicted
        ]
        if not failed_indices:
            print("No misclassified images.")
            return

        columns = min(4, len(failed_indices))
        rows = (len(failed_indices) + columns - 1) // columns
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(3 * columns, 3.5 * rows),
            squeeze=False,
        )
        for axis, index in zip(axes.flat, failed_indices):
            image_path, image_pixels = image_data[index]
            expected = test_data[index][1]
            predicted = int(predictions[index])
            axis.imshow(image_pixels, cmap="gray", vmin=0, vmax=255)
            axis.set_title(
                f"{image_path.name}\n"
                f"Expected: {rhythm_names[expected]}\n"
                f"Predicted: {rhythm_names[predicted]}"
            )
            axis.axis("off")

        for axis in axes.flat[len(failed_indices):]:
            axis.axis("off")

        figure.tight_layout()
        plt.show()

    return(test_accuracy)