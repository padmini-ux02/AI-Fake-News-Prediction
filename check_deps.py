import importlib

packages = [
    "fastapi", "uvicorn", "torch", "torchvision", "transformers", "PIL", "shap", "lime", 
    "pymongo", "streamlit", "dotenv", "requests", "sklearn", "pandas", "numpy", "cv2", "captum",
    "sqlalchemy", "schedule", "feedparser", "bs4", "tqdm"
]

missing = []
for pkg in packages:
    try:
        if pkg == "PIL":
            importlib.import_module("PIL")
        elif pkg == "dotenv":
            importlib.import_module("dotenv")
        elif pkg == "sklearn":
            importlib.import_module("sklearn")
        elif pkg == "cv2":
            importlib.import_module("cv2")
        elif pkg == "bs4":
            importlib.import_module("bs4")
        else:
            importlib.import_module(pkg)
        print(f"✓ {pkg} is installed")
    except ImportError:
        print(f"✗ {pkg} is MISSING")
        missing.append(pkg)

if not missing:
    print("\nAll required packages are installed!")
else:
    print(f"\nMissing packages: {', '.join(missing)}")
