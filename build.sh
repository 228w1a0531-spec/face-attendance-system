#!/usr/bin/env bash
set -o errexit

python -m pip install --upgrade pip
pip install -r requirements.txt

python manage.py download_face_models
python manage.py collectstatic --noinput
python manage.py migrate --noinput
python manage.py ensure_superuser
python manage.py import_student_dataset

if [ -d "student dataset" ]; then
  python manage.py process_student_dataset
  python manage.py calibrate_recognition --save || true
fi
