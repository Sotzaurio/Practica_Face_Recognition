import cv2
import os
import face_recognition

# Ruta a la carpeta con rostros conocidos
imageFacesPath = r"C:/Users/georg/Documents/VisionPc/Parcial 2/3.10.9/known_faces"

# Listas para codificaciones y nombres
facesEncodings = []
facesNames = []

# Nombres personalizados (opcional)
customNames = ["Jorge", "Emma", "Abel"]  # Ajusta si es necesario

# Leer imágenes y generar codificaciones
for idx, file_name in enumerate(os.listdir(imageFacesPath)):
    image_path = os.path.join(imageFacesPath, file_name)
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    encodings = face_recognition.face_encodings(image_rgb)
    if encodings:
        facesEncodings.append(encodings[0])
        if idx < len(customNames):
            facesNames.append(customNames[idx])
        else:
            facesNames.append(os.path.splitext(file_name)[0])
    else:
        print(f"[!] No se detectó rostro en: {file_name}")

# Inicializar cámara
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

print("✅ Rostros cargados:", facesNames)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detectar ubicaciones de rostros y codificarlos
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(facesEncodings, face_encoding, tolerance=0.6)
        name = "Desconocido"
        color = (50, 50, 255)

        if True in matches:
            match_index = matches.index(True)
            name = facesNames[match_index]
            color = (125, 220, 0)

        # Dibujar resultados
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom), (right, bottom + 30), color, cv2.FILLED)
        cv2.putText(frame, name, (left + 5, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    cv2.imshow("Reconocimiento Facial", frame)

    # Salir con ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

