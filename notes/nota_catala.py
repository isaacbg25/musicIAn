
import numpy as np
from PIL import Image, ImageDraw

mida=140
imatge= Image.new("L", (mida,mida),color=255)
r=5 #així ho posem tot en mode 28 ja que al final ho reescalarem a 28
separacio= 4*r
y_inicial=4*r
for i in range(5):
    y=y_inicial+i*separacio
    ImageDraw.Draw(imatge).line((0,y,28*r-1,y),fill=0,width=2)

dibuix=ImageDraw.Draw(imatge)

y_notes = {
    "Re4": 22*r,
    "Mi4": 20*r,
    "Fa4": 18*r,
    "Sol4": 16*r,
    "La4": 14*r,
    "Si4": 12*r,
    "Do5": 10*r,
    "Re5": 8*r,
    "Mi5": 6*r,
    "Fa5": 4*r,
    "Sol5": 2*r,
}

def pentagrama(inclinacio,separacio= 4*r, y_inicial=4*r,):
    mida=140
    imatge= Image.new("L", (mida,mida),color=255)
    for i in range(5):
        y=y_inicial+i*separacio
        ImageDraw.Draw(imatge).line((0,y-inclinacio,28*r-1,y+inclinacio),fill=0,width=2)
    return imatge

def dibuixar_negra(nota,descentre,inclinacio,imatge):
    x=14*r+descentre*r
    octava = int(nota[-1])
    y=y_notes[nota]
    dibuix=ImageDraw.Draw(imatge)
    dibuix.ellipse((x-2*r,y-2*r,x+2*r,y+2*r),fill=1,width=1)
    if octava==5:
        y_punta=min(y+16*r, imatge.height-1)
        dibuix.line((x-2*r,y-2*r,x-2*r-inclinacio,y_punta),fill=0,width=3)
    else:
        y_punta=max(0, y-16*r)
        dibuix.line((x+2*r,y,x+2*r-inclinacio,y_punta),fill=0,width=3)
    return imatge

def dibuixar_corxera(nota, descentre, inclinacio, imatge):
    x = 14*r + descentre*r
    octava = int(nota[-1])
    y = y_notes[nota]
    dibuix = ImageDraw.Draw(imatge)

    dibuix.ellipse((x-2*r, y-2*r, x+2*r, y+2*r),fill=0)

    if octava == 5:
        x_plica = x - 2*r - inclinacio
        y_punta = min(y + 16*r, imatge.height - 1)
        dibuix.line((x-2*r, y-2*r, x_plica, y_punta), fill=0, width=3)
        dibuix.line([(x_plica, y_punta),(x_plica+6*r, y_punta-3*r),(x_plica+4*r, y_punta-7*r)],fill=0, width=3)
    else:
        x_plica = x + 2*r - inclinacio
        y_punta = max(0, y - 16*r)
        dibuix.line(
            (x+2*r, y, x_plica, y_punta),
            fill=0, width=3
        )
        dibuix.line(
            [(x_plica, y_punta),
             (x_plica+6*r, y_punta+3*r),
             (x_plica+4*r, y_punta+7*r)],
            fill=0, width=3
        )

    return imatge

def dibuixar_blanca(nota, descentre, inclinacio, imatge):
    x = 14*r + descentre*r
    octava = int(nota[-1])
    y = y_notes[nota]
    dibuix = ImageDraw.Draw(imatge)

    dibuix.ellipse(
        (x-2*r, y-2*r, x+2*r, y+2*r),
        fill=255, outline=0, width=2
    )

    if octava == 5:
        y_punta = min(y + 16*r, imatge.height - 1)
        dibuix.line(
            (x-2*r, y-2*r, x-2*r-inclinacio, y_punta),
            fill=0, width=3
        )
    else:
        y_punta = max(0, y - 16*r)
        dibuix.line(
            (x+2*r, y, x+2*r-inclinacio, y_punta),
            fill=0, width=3
        )

    return imatge

def dibuixar_doblet(nota1, nota2, descentre1, descentre2,
                    inclinacio, imatge):
    x1 = 14*r + (descentre1-4)*r
    y1 = y_notes[nota1]
    x2 = 14*r + (descentre2+4)*r
    y2 = y_notes[nota2]
    dibuix = ImageDraw.Draw(imatge)

    # Les dues piques d'un doblet han d'anar en la mateixa direcció.
    direccio = 1 if (y1+y2)/2 >= 12*r else -1

    for x, y in ((x1, y1), (x2, y2)):
        dibuix.ellipse((x-2*r, y-2*r, x+2*r, y+2*r), fill=0, width=1)

    if direccio == 1:
        inici1 = (x1+2*r, y1)
        inici2 = (x2+2*r, y2)
        punta1 = (x1+2*r-inclinacio, max(0, y1-16*r))
        punta2 = (x2+2*r-inclinacio, max(0, y2-16*r))
    else:
        inici1 = (x1-2*r, y1)
        inici2 = (x2-2*r, y2)
        punta1 = (x1-2*r-inclinacio, min(imatge.height-1, y1+16*r))
        punta2 = (x2-2*r-inclinacio, min(imatge.height-1, y2+16*r))

    dibuix.line((inici1, punta1), fill=0, width=3)
    dibuix.line((inici2, punta2), fill=0, width=3)
    dibuix.line((punta1, punta2), fill=0, width=5)
    return imatge

imatge_1=dibuixar_doblet("Do5","Fa4",0,3,8,pentagrama(3))

imatge_1.save("prova.png")

#generar el dataset
import csv
from pathlib import Path
n_training = 100
n_validation = 20
n_test = 1
numbers=[n_training, n_validation, n_test]
directories=["training_dataset", "validation_dataset", "test_dataset"]
n_classes = 0

for i in range(len(numbers)):

    arrel = Path(__file__).resolve().parent / directories[i]
    carpeta_imatges = arrel / "imatges"
    carpeta_imatges.mkdir(parents=True, exist_ok=True)
    
    for old_image in carpeta_imatges.glob("*.png"):
        old_image.unlink()

    ritmes = {
        "negra": dibuixar_negra,
        "corxera": dibuixar_corxera,
        "blanca": dibuixar_blanca,
    }

    n = numbers[i] # number of images per class

    with (arrel / "etiquetes.csv").open("w", newline="", encoding="utf-8") as fitxer_csv:
        camps = ["fitxer", "nota1","nota2", "ritme"]
        escriptor = csv.DictWriter(fitxer_csv, fieldnames=camps)
        escriptor.writeheader()

        for nota in y_notes:
            for ritme, funcio_dibuixar in ritmes.items():
                n_classes = n_classes +1
                for i in range(n):
                    inclinacio = max(-5, min(5, int(np.rint(np.random.normal(0, 2)))))
                    inclinacio_plica = max(-10, min(10, int(np.rint(np.random.normal(0, 2)))))
                    descentre = max(-10, min(10, int(np.rint(np.random.normal(0, 2)))))
                    imatge = funcio_dibuixar(nota,descentre,inclinacio_plica,pentagrama(inclinacio))
                    imatge = imatge.resize((28, 28))

                    nom = f"{nota}_{ritme}_{i:04d}.png"
                    ruta_imatge = carpeta_imatges / nom
                    imatge.save(ruta_imatge)

                    escriptor.writerow({
                        "fitxer": str(ruta_imatge.relative_to(arrel)),
                        "nota1": nota,
                        "nota2": "",
                        "ritme": ritme })

        for nota1 in y_notes:
            for nota2 in y_notes:
                n_classes = n_classes +1
                for i in range(n):
                    inclinacio = max(-5, min(5, int(np.rint(np.random.normal(0, 2)))))
                    inclinacio_plica = max(-10, min(10, int(np.rint(np.random.normal(0, 2)))))
                    descentre1 = max(-3, min(3, int(np.rint(np.random.normal(0, 2)))))
                    descentre2 = max(-3, min(3, int(np.rint(np.random.normal(0, 2)))))

                    imatge = dibuixar_doblet(
                        nota1, nota2, descentre1, descentre2,
                        inclinacio_plica, pentagrama(inclinacio)
                    ).resize((28, 28))

                    nom = f"{nota1}_{nota2}_doblet_{i:04d}.png"
                    ruta_imatge = carpeta_imatges / nom
                    imatge.save(ruta_imatge)

                    escriptor.writerow({
                        "fitxer": str(ruta_imatge.relative_to(arrel)),
                        "nota1": nota1,
                        "nota2": nota2,
                        "ritme": "doblet",
                    })
print('number of classses:', n_classes)