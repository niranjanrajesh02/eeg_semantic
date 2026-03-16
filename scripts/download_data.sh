#!/bin/bash

DOWNLOAD_DIR="/data/things_eeg2_raw"   # <-- change this



echo "Downloading Subject 4..."
curl -L --progress-bar \
     "https://ndownloader.figshare.com/files/33247361" \
     -o "$DOWNLOAD_DIR/sub-04.zip"

echo "Done! Sub-04 complete."

#s1 - https://ndownloader.figshare.com/files/33244238
#s2 - https://ndownloader.figshare.com/files/33247340
#s3 - https://ndownloader.figshare.com/files/33247355
#s4 - https://ndownloader.figshare.com/files/33247361