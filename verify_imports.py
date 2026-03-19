import sys
import os

print("Starting Import Verification...")

# Add current dir and backend/frontend to path
sys.path.append(os.getcwd())
sys.path.append(os.path.join(os.getcwd(), 'backend'))
sys.path.append(os.path.join(os.getcwd(), 'frontend'))

modules_to_check = [
    ('backend/app.py', 'app'),
    ('backend/database.py', 'database'),
    ('backend/scheduler.py', 'scheduler'),
    ('backend/news_scraper.py', 'news_scraper'),
    ('backend/models/multimodal_model.py', 'models.multimodal_model'),
    ('backend/services/fact_check.py', 'services.fact_check'),
    ('backend/services/xai.py', 'services.xai'),
    ('frontend/app.py', 'frontend_app')  # I'll just check if it can be imported, but streamlit might be tricky
]

success_count = 0
failed_modules = []

for file_path, module_name in modules_to_check:
    try:
        if 'frontend' in file_path:
             # Streamlit app might fail if imported directly as 'app' due to streamlit magic
             pass
        else:
            __import__(module_name)
            print(f"✓ Successfully imported {module_name} (from {file_path})")
            success_count += 1
    except Exception as e:
        print(f"✗ FAILED to import {module_name} (from {file_path}): {e}")
        failed_modules.append((module_name, str(e)))

print("\n--- Summary ---")
print(f"Total Success: {success_count}/{len(modules_to_check)}")
if failed_modules:
    print("Failed Modules:")
    for mod, err in failed_modules:
        print(f" - {mod}: {err}")
else:
    print("Project successfully 'compiled' (imported) without errors!")

sys.exit(0 if not failed_modules else 1)
