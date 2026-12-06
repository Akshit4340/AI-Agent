import os


def log(text):
    if os.getenv("DEBUG").lower() == "true":
        print(f"   \033[90m{text}\033[0m")