from __future__ import print_function
import os
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import google.auth.exceptions
import io
import pickle


FILENAME_PREFIX = "gfs_germany_12utc_"
LOCAL_DIR = Path("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/ee_weather_forecast")
LOCAL_DIR.mkdir(parents=True, exist_ok=True)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


def get_drive_service():
    """Logs into Google Drive with credentials.json and token_drive.pickle and gets the thing working."""
    creds = None
    token_path = Path("token_drive.pickle")

    if token_path.exists():
        with token_path.open("rb") as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except google.auth.exceptions.RefreshError:
                creds = None
        if not creds:
            flow = InstalledAppFlow.from_client_secrets_file("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with token_path.open("wb") as token:
            pickle.dump(creds, token)

    service = build("drive", "v3", credentials=creds)
    return service


def list_matching_files(service):
    """Gets all Drive files whose name starts with the prefix we care about."""
    files = []
    page_token = None
    query = (
        f"name contains '{FILENAME_PREFIX}' "
        f"and mimeType!='application/vnd.google-apps.folder' "
        f"and trashed=false"
    )

    while True:
        response = (
            service.files()
            .list(
                q=query,
                spaces="drive",
                fields="nextPageToken, files(id, name, size, mimeType)",
                pageToken=page_token,
            )
            .execute()
        )
        files.extend(response.get("files", []))
        page_token = response.get("nextPageToken", None)
        if page_token is None:
            break
    return files


def download_file(service, file_id, filename):
    """Downloads one file. If it's already there, whatever, just skip it."""
    local_path = LOCAL_DIR / filename
    if local_path.exists():
        print(f"➡ File already exists, skipping: {filename}")
        return

    request = service.files().get_media(fileId=file_id)
    fh = io.FileIO(local_path, "wb")
    downloader = MediaIoBaseDownload(fh, request)

    done = False
    while not done:
        status, done = downloader.next_chunk()
        if status:
            print(f"Download {filename}: {int(status.progress() * 100)}%")


def main():
    service = get_drive_service()

    files = list_matching_files(service)
    print(f"🔍 Found {len(files)} files starting with '{FILENAME_PREFIX}'.")

    for f in files:
        name = f["name"]
        size_mb = int(f.get("size", 0)) / (1024 * 1024)
        print(f"\nWorking on: {name} (~{size_mb:.1f} MB)")
        download_file(service, f["id"], name)

    print(f"Local folder: {LOCAL_DIR.resolve()}")


if __name__ == "__main__":
    main()