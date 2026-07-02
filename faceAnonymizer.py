import cv2
import numpy as np
from numpy import ndarray

def setDetector(frameShape: ndarray) :
    frame_h, frame_w = frameShape[:2]
    detector = cv2.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx",
                                         "",
                                         (frame_w, frame_h),
                                         score_threshold=0.5)
    return detector

def clampRect(x, y, w, h, imgW, imgH):
    x1 = max(0,x)
    y1 = max(0,y)

    x2 = min(imgW, x+w)
    y2 = min(imgH, y+h)

    if x2 <= x1 or  y2 <= y1:
        return None

    return [x1, y1, x2, y2]

def detectFaces(faces, frame):
    if faces is not None:
        frame_h, frame_w = frame.shape[:2]

        facesDetectedList = []
        for face in faces:
            # face = [x, y, w, h, landmarks..., score]
            x, y, bw, bh = face[:4].astype(int)

            rect = clampRect(x, y, bw, bh, frame_w, frame_h)
            if rect is None:
                continue

            facesDetectedList.append(rect)
            #cv2.rectangle(frame, (rect[0], rect[1]), (rect[2], rect[3]), (0, 255, 0), 2)

        if len(facesDetectedList) > 0:
            return np.array(facesDetectedList)
    return None

def blurFaces(frame, faces):
    if faces is not None:
        for face in faces :
            x1, y1, x2, y2 = face[:4]
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            face_w = x2 - x1
            face_h = y2 - y1
            # En base al ancho y alto se calcula un tamaño de kernel impar
            kernel = max(15, ((min(face_w, face_h) // 3) | 1))

            blurred = cv2.GaussianBlur(roi, (kernel, kernel), 0)
            frame[y1:y2, x1:x2] = blurred


def pixelate_face_region(frame, faces, block_size: int):
    if faces is not None:
        for face in faces:
            x1, y1, x2, y2 = face[:4]
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return

            h, w = roi.shape[:2]
            # Evitar tamaños de bloque y ROI's muy pequeños.
            safe_block = max(1, block_size)

            # Imagen intermedia más pequeña -> pixelación más fuerte.
            small_w = max(1, w // safe_block)
            small_h = max(1, h // safe_block)

            # Reducir y luego ampliar la imagen con nearest-neighbor, para obtener efecto mosaico, (pixelado).
            temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            pixelated = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

            frame[y1:y2, x1:x2] = pixelated

def __main__() :
    webcam = cv2.VideoCapture(0)

    # Preparar el detector
    ret, frame = webcam.read()
    if ret:
        detector = setDetector(frame.shape)
    else :
        raise RuntimeError(f"No se pudo leer el frame in inicial de la camara")

    while True:
        ret, frame = webcam.read()
        if ret:
            # Actualizar input size del modelo
            frame_h, frame_w = frame.shape[:2]
            detector.setInputSize((frame_w, frame_h))

            # Procesamiento
            _, faces = detector.detect(frame)
            detectedFaces = detectFaces(faces, frame)
            print(f"caras detectadas : \n{detectedFaces}")
            # blurFaces(frame, detectedFaces)
            pixelate_face_region(frame, detectedFaces, 15)


            # Mostrar Frame
            cv2.imshow("frame", frame)
            key = cv2.waitKey(20)
            if key & 0xFF == ord('q'):
                break
    webcam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__" :
    __main__()