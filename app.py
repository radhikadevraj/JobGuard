from flask import Flask, render_template, request
import pickle
import re
import pytesseract
from PIL import Image
import cv2
from faster_whisper import WhisperModel
import os
import tempfile
if os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
else:
    pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"

whisper_model = None
app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load TF-IDF vectorizer
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


# Check for common job fraud warning signs
def analyze_warning_signs(text):
    text = text.lower()
    warning_signs = []

    patterns = [
        (r"registration fee|processing fee|application fee|training fee|pay.*job|deposit.*job",
         "The job may require an upfront payment."),
        (r"guaranteed job|guaranteed placement|100% placement|guaranteed income",
         "The posting promises guaranteed employment or income."),
        (r"no experience required.*high salary|earn.*(per|/)\s*(day|month|week)|easy money|quick money",
         "The posting may promise unusually easy or high earnings."),
        (r"bank password|otp|one.time password|credit card details",
         "The posting may request sensitive financial or personal information."),
        (r"whatsapp only|telegram only|contact only on whatsapp",
         "The employer may be avoiding normal recruitment channels.")
    ]

    for pattern, warning in patterns:
        for match in re.finditer(pattern, text):
            before_match = text[max(0, match.start() - 40):match.start()]

            # Ignore a fee mention when the text says no fee is required
            if "fee" in match.group() and re.search(
                r"\b(no|without|not|never|doesn't|does not)\b",
                before_match
            ):
                continue

            warning_signs.append(warning)
            break

    return warning_signs


def extract_text_from_image(image_file):
    image = Image.open(image_file.stream)
    return pytesseract.image_to_string(image)
def extract_text_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    extracted_text = []

    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(int(fps * 2), 1)
    frame_count = 0
    processed_frames = 0

    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            break

        if frame_count % interval == 0 and processed_frames < 30:
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )
            image = Image.fromarray(rgb_frame)
            text = pytesseract.image_to_string(image)

            if text.strip():
                extracted_text.append(text)

            processed_frames += 1

        frame_count += 1

    cap.release()
    return " ".join(extracted_text)

def extract_audio_from_video(video_path):
    global whisper_model

    if whisper_model is None:
        whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8"
        )

    segments, info = whisper_model.transcribe(
        video_path,
        beam_size=5
    )

    audio_text = " ".join(
        segment.text for segment in segments
    )

    return audio_text
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    print("PREDICT ROUTE STARTED", flush=True)

    job_description = request.form.get(
        'job_description', ''
    ).strip()
    image_file = request.files.get('job_image')
    video_file = request.files.get('job_video')

    if image_file and image_file.filename:
        try:
            extracted_text = extract_text_from_image(image_file)
            print("OCR TEXT:", extracted_text, flush=True)
            job_description += " " + extracted_text
        except Exception as e:
            app.logger.exception("IMAGE OCR FAILED")
            return render_template(
                'index.html',
                prediction=f"Image processing error: {str(e)}"
            )

    if video_file and video_file.filename:
        with tempfile.NamedTemporaryFile(
            suffix=".mp4", delete=False
        ) as temp_video:
            video_path = temp_video.name

        try:
            video_file.save(video_path)

            video_text = extract_text_from_video(video_path)
            audio_text = extract_audio_from_video(video_path)

            job_description += " " + video_text + " " + audio_text

        finally:
            if os.path.exists(video_path):
                os.remove(video_path)

    if not job_description.strip():
        return render_template(
            'index.html',
            prediction="Please enter a job description."
        )

    # Convert text into numerical features
    transformed_text = vectorizer.transform(
        [job_description]
    )

    # Predict whether the job is fake
    prediction = model.predict(transformed_text)[0]

    # Calculate model confidence
    probabilities = model.predict_proba(
        transformed_text
    )[0]

    confidence = max(probabilities) * 100

    # Analyze warning signs
    warning_signs = analyze_warning_signs(
        job_description
    )

    # Determine risk level
    if prediction == 1 or len(warning_signs) >= 2:
        risk_level = "High"
    elif len(warning_signs) == 1:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    if prediction == 1:
        result = "This job is likely FAKE!"
    else:
        result = "This job is likely REAL!"

    if not warning_signs:
        warning_signs = [
            "No common warning signs were detected."
        ]

    return render_template(
        'index.html',
        prediction=result,
        confidence=round(confidence, 2),
        risk_level=risk_level,
        warning_signs=warning_signs
    )


if __name__ == '__main__':
    app.run(debug=True)