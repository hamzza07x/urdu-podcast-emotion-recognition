import glob
import os

OLD = 'if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")'
NEW = ('if hasattr(sys.stdout, "reconfigure"):\n'
       '    sys.stdout.reconfigure(encoding="utf-8", errors="replace")')

for path in glob.glob(os.path.join(os.path.dirname(__file__), "*.py")):
    text = open(path, encoding="utf-8").read()
    if OLD in text:
        open(path, "w", encoding="utf-8", newline="").write(text.replace(OLD, NEW))
        print("patched", os.path.basename(path))
