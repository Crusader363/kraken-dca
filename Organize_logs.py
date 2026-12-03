import os
import re
import shutil
from datetime import datetime

# Root folder containing the logs
ROOT_FOLDER = os.path.dirname(os.path.abspath(__file__))

# Regex to match files like dca_YYYYMMDD_HHMMSS (with or without .log/.txt)
LOG_PATTERN = re.compile(r"^dca_(\d{8})_(\d{6})(\..+)?$")

def organize_logs():
    for file_name in os.listdir(ROOT_FOLDER):
        match = LOG_PATTERN.match(file_name)
        if not match:
            continue

        date_str = match.group(1)  # YYYYMMDD
        try:
            date_obj = datetime.strptime(date_str, "%Y%m%d")
            year = date_obj.year
            month_name = date_obj.strftime("%B")

            # Build folder name and path
            folder_name = f"DCA Logs {month_name}-{year}"
            folder_path = os.path.join(ROOT_FOLDER, folder_name)
            os.makedirs(folder_path, exist_ok=True)

            # Move the log file
            src = os.path.join(ROOT_FOLDER, file_name)
            dst = os.path.join(folder_path, file_name)
            shutil.move(src, dst)
            print(f"Moved {file_name} -> {folder_name}")

        except ValueError:
            print(f"Skipping invalid date format: {file_name}")

if __name__ == "__main__":
    organize_logs()
