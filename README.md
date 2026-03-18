# Deep Learning Facial Recognition with Privacy

This project is a minimal demo of a facial recognition system built on Python using TensorFlow/Keras, OpenCV, and Flask. The system includes a privacy-preserving step where detected faces are anonymized before embedding extraction. 

**Credit:** made by kganya mayeza

## Features

- Convolutional neural network (CNN) for facial recognition embeddings.
- Privacy techniques:
  - faces are blurred prior to display
  - embeddings are pseudonymized (hashed and mapped to surrogate IDs)
  - **background blur option**: blurs the background of captured frames to hide location/surroundings
  - **metadata stripping**: removes EXIF and other embedded data from images
- Real-time camera integration via OpenCV (`/recognize` endpoint uses the most recent streamed frame).
- Simple Flask web interface.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the server:
   ```bash
   python app.py
   ```
4. **Important:** open your browser at `http://localhost:5000`. Do **not** open `templates/index.html` directly from the file system – the recognition button depends on the Flask backend being available, and fetching `/recognize` will fail with a network error if the page is loaded via the `file://` protocol.

5. Once the page loads you can:
   - Check the **"Blur background (privacy)"** checkbox to hide your surroundings.
   - Click **Capture from browser camera** to send a frame to the server.
   - The server will strip metadata and optionally blur the background before running face detection and pseudonymization.

### Quick standalone demo

If you just want to exercise the face detection / embedding pipeline without opening a browser,
use the `demo.py` script provided:

```bash
python demo.py             # grab one frame from your webcam
python demo.py ./face.jpg  # or supply the path to an image file
```

The script prints the number of faces detected and the pseudonym assigned by the system.

> **Note:** `demo.py` is a command‑line utility, not a web server. To "run on localhost" you simply execute it with Python; it does not provide an HTTP endpoint. If you want the web interface, start `app.py` as described above.

5. ...

## Notes

This is a lightweight educational project; training data and performance are minimal. The anonymization step simply blurs faces before passing to the recognition pipeline, and a pseudonymization workflow maps computed embeddings to surrogate identifiers instead of real names. A standalone `demo.py` script lets you run the core detection/embedding/pseudonym logic from the command line, which is handy for quickly testing or demonstrating the code without starting the Flask app. The background blur and metadata stripping features protect your location and surroundings from being recorded or exposed. In a production system, more advanced privacy measures (secure storage, encryption, differential privacy, encrypted video transmission, etc.) would be required.
