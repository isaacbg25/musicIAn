from retall.retall import segment_measure, add_to_dataset
from notes.notes import generate_dataset
from entrenador.entrenador import train_models, prediction, retrain, handwritten_accuracy
from entrenador.baseline import compare_rhythm_baseline
import matplotlib.pyplot as plt
from pathlib import Path

#generate_dataset(n_test=100, n_training=700, n_validation=400, note_size_variation=1, offset1=0, offset2=0, stem_width_variation=2, stem_inset=5, staff_margin=3, rotation_range=3.0, translation_range=2, scale_range=0.08, noise_std=3.0, tone_variation=25, line_degradation=0.15)

#train_models(n_in=2100,note=False,l2_lambda=70.0, r_eta=0.3, r_epochs=10, r_mini_batch_size=20)
#segment_measure("mozart_requie.png", vertical_margin=0.5, horizontal_margin=0)
#prediction(note=False)

#results= compare_rhythm_baseline()
#x=results["neural_network"]["class_accuracy"]


add_to_dataset("t8.png",output_dir=Path(__file__).parent.resolve()/"notes"/"handwritten_test_dataset") #add real images to do the test in hanwritten digits
#handwritten_accuracy()


#add_to_dataset("r19.png")
#retrain(mini_batch_size=5, eta=0.1)


# eta=[0.03,0.3,3,30]
# accuracy=[]
# for i in eta:
#     n,a=train_models(n_in=2100,note=False,l2_lambda=200.0, r_eta=eta, r_epochs=10, r_mini_batch_size=20)
#     accuracy.append(a)
# plt.plot(eta,accuracy)
# plt.show()


# import pandas as pd
# from entrenador.baseline import compare_rhythm_baseline

# results = compare_rhythm_baseline(verbose=False)

# taula = pd.DataFrame({
#     "Baseline": results["baseline"]["class_accuracy"],
#     "Xarxa neuronal": results["neural_network"]["class_accuracy"],
# })

# taula.loc["Accuracy global"] = [
#     results["baseline"]["accuracy"],
#     results["neural_network"]["accuracy"],
# ]
# taula.loc["Balanced accuracy"] = [
#     results["baseline"]["balanced_accuracy"],
#     results["neural_network"]["balanced_accuracy"],
# ]

# print(taula)