import cv2
import os
from pathlib import Path

def segmentar_compas(ruta_imatge, carpeta_sortida=Path(__file__).parent.resolve() / "retall" /"notes_segmentades"):
    # 1. Carregar la imatge en escala de grisos
    img = cv2.imread(ruta_imatge)
    if img is None:
        raise FileNotFoundError(f"No s'ha pogut llegir la imatge: {ruta_imatge}")
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Binarització (Passar a blanc i negre pur amb Otsu)(tria un llindar de color entre 0 i 255, ex 50 que tots els pixels amb valor major a 50 seràn blancs (canviarem el seu valor a 255) i la resta negres pur(valor, 0))
    # Invertim els colors perquè les figures (negre) siguin blanques (255) i el fons negre (0)
    _, thresh = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    #treure pentagrama
    kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, img.shape[1] // 5), 1))
    linies_horitzontals = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_horizontal)
    thresh_sense_linies = cv2.subtract(thresh, linies_horitzontals)

    #unir notes tallades
    kernel_unir = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
    thresh_sense_linies = cv2.morphologyEx(thresh_sense_linies, cv2.MORPH_CLOSE, kernel_unir)

    cv2.imshow("Threshold sense linies", thresh_sense_linies)
    cv2.waitKey(0)  # Espera que premis una tecla
    cv2.destroyAllWindows()

    # 3. Trobar els contorns de les figures
    contours, _ = cv2.findContours(thresh_sense_linies, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 4. Extreure les caixes delimitadores (bounding boxes) i filtrar
    capses = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        
        # Filtre de mida: evitem sorolls molt petits o línies horitzontals llargues del pentagrama
        # (Aquests valors s'ajusten segons la mida de la teva imatge)
        toca_marge_dret = x + w >= img.shape[1] - 1
        if (
            w >= 4
            and h >= 10
            and w <= 200
            and h <= 200
            and area >= 10
            and not toca_marge_dret
        ):
            capses.append((x, y, w, h))

    # 5. ORDENACIÓ CRÍTICA: D'esquerra a dreta segons la coordenada X
    capses_ordenades = sorted(capses, key=lambda b: b[0])

    # 6. Retall i guardar cada nota segmentada
    os.makedirs(carpeta_sortida, exist_ok=True)
    
    for i, (x, y, w, h) in enumerate(capses_ordenades):
        # Fem un petit marge de seguretat (padding) perquè no quedi tallat al ras
        marge = 4
        x_inici = max(0, x - marge)
        y_inici = max(0, y - marge*10)
        x_fi = min(img.shape[1], x + w + marge)
        y_fi = min(img.shape[0], y + h + marge*10)

        # Retallem la nota de la imatge original en gris (o binaritzada)
        retall = gris[y_inici:y_fi, x_inici:x_fi]
        
        # Redimensionar a 28x28 píxels (la mida estàndard que demanarà la CNN)
        retall_redimensionat = cv2.resize(retall, (28, 28))
        #retall_redimensionat=retall_redimensionat[5:-5,:]
        # Guardar la imatge segmentada
        ruta_fitxer = os.path.join(carpeta_sortida, f"nota_{i:02d}.png")
        cv2.imwrite(ruta_fitxer, retall_redimensionat)

    print(f"S'han segmentat i guardat {len(capses_ordenades)} notes correctament!")


directori_script = os.path.dirname(os.path.abspath(__file__))
segmentar_compas(os.path.join(directori_script, "mozart_requie.png"))