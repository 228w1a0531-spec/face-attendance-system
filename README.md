# Face Recognition-Based Student Attendance Monitoring System

Django + OpenCV (YuNet & SFace) + SQLite/PostgreSQL + Gmail SMTP student attendance system with batch dataset enrollment, new-person registration, threshold calibration, dual-mode live webcam recognition (Browser WebRTC + Local OpenCV), installable PWA support, and production deployment configs for **Render** and **Vercel**.

## Key Features
- **Batch Dataset Enrollment**: Scans all 14 mapped student folders (`student 1`..`student 14` and `studnet 9`), validates images with YuNet, extracts 128-D SFace embeddings, builds normalized student-level embeddings, and exports CSV reports.
- **Add Any New Person Anytime**: Register new students outside the dataset at `/register/` (upload or webcam capture), edit student profiles/emails at `/students/<id>/edit/`, and add/remove face samples at `/students/<id>/samples/`.
- **Dual-Mode Live Recognition (`/camera/`)**:
  - **Browser Webcam (Works Locally, Mobile, Render & Vercel)**: Captures frames in the browser via `getUserMedia`, sends to `POST /api/recognize-frame/`, and draws live bounding boxes + similarity scores on an overlay canvas.
  - **Server Local Webcam (Localhost Only)**: MJPEG stream via `cv2.VideoCapture`.
- **Installable App (PWA)**: Includes `manifest.webmanifest`, service worker (`/sw.js`), app icons, and an **Install App** button for Chrome/Edge/Android.
- **Note on Models & Liveness**: Uses official pretrained OpenCV Zoo YuNet and SFace models (not retrained on your dataset). Liveness / anti-spoofing is **not** implemented.

## Local Windows PowerShell Setup
```powershell
cd C:\Users\nomul\Downloads\face_attendance_system_dataset_module\face_attendance_system
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python manage.py download_face_models
python manage.py migrate
python manage.py createsuperuser
python manage.py import_student_dataset
python manage.py process_student_dataset
python manage.py calibrate_recognition --save
python manage.py collectstatic --noinput
python manage.py runserver
```

## Deploying to Render (Recommended for Full Persistence)
1. Push the `face_attendance_system/` project folder to a GitHub repository.
2. In Render Dashboard, choose **New -> Blueprint** (uses `render.yaml`) or create a **Web Service** (`buildCommand: ./build.sh`, `startCommand: gunicorn config.wsgi:application --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120`) + a **PostgreSQL** database.
3. Set environment variables in Render: `EMAIL_HOST_USER`, `EMAIL_HOST_PASSWORD` (Google App Password), `DEFAULT_FROM_EMAIL`, `DJANGO_SUPERUSER_USERNAME`, `DJANGO_SUPERUSER_EMAIL`, `DJANGO_SUPERUSER_PASSWORD`.
4. Render automatically runs `build.sh` (downloads ONNX models, collects static files, runs migrations, creates superuser, imports & enrolls dataset).

## Deploying to Vercel
1. Connect the repository to Vercel (root directory set to `face_attendance_system` if nested) — `vercel.json` configures Fluid Compute + `config/wsgi.py`.
2. **Important for Vercel**: Serverless functions have an ephemeral filesystem, so SQLite data will NOT persist across deployments/cold starts unless you set `DATABASE_URL` to an external PostgreSQL database (such as Neon or Supabase from the Vercel Marketplace).
3. Set environment variables in Vercel Project Settings: `SECRET_KEY`, `DEBUG=False`, `DATABASE_URL`, `EMAIL_HOST_USER`, `EMAIL_HOST_PASSWORD`, `DEFAULT_FROM_EMAIL`, `DJANGO_SUPERUSER_USERNAME`, `DJANGO_SUPERUSER_PASSWORD`.
4. After first deploy (or locally against `DATABASE_URL`), run `python manage.py migrate`, `ensure_superuser`, and `process_student_dataset` so your Postgres database is populated.
