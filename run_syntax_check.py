import os
import py_compile
import sys

def check_file(path):
    try:
        py_compile.compile(path, doraise=True)
        print(f"PASS: {path}")
        return True
    except py_compile.PyCompileError as e:
        print(f"FAIL: {path} - {e}")
        return False

files = [
    'backend/app.py',
    'backend/database.py',
    'backend/scheduler.py',
    'backend/news_scraper.py',
    'backend/train.py',
    'backend/create_dummy_dataset.py',
    'backend/models/multimodal_model.py',
    'backend/services/fact_check.py',
    'backend/services/xai.py',
    'frontend/app.py'
]

all_pass = True
for f in files:
    if os.path.exists(f):
        if not check_file(f):
            all_pass = False
    else:
        print(f"SKIP: {f} (File not found)")

if all_pass:
    print("\nPROJECT COMPILED WITHOUT SYNTAX ERRORS!")
    sys.exit(0)
else:
    print("\nCOMPILE ERRORS FOUND!")
    sys.exit(1)
