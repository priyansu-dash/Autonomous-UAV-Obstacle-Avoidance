#!/bin/bash

# Target directory
SEARCH_DIR="$HOME/PX4-Autopilot"

echo "Searching for 'number of good matches' in C++ files within $SEARCH_DIR..."

# Use grep to recursively search for the string in C/C++ source and header files, ignoring case (-i)
grep -rni --include=\*.{cpp,cc,c,hpp,h} "number of good matches" "$SEARCH_DIR"

echo "Search complete."
