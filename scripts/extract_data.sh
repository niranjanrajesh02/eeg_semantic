#!/bin/bash

ZIP_DIR="/data/things_eeg2_raw"


echo "Extracting Subject 4..."

unzip -o "$ZIP_DIR/sub-04.zip" -d "$ZIP_DIR/sub-04"
echo "Done extracting subject 4."
