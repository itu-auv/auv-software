#!/usr/bin/env bash
# Run on the vehicle (Jetson): copies the DDS settings to the home directory, where the
# shells, auv_launch.sh and the hardware interface container read them.
# They are copies, not links, so checking out a branch without this directory breaks nothing.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)

for f in cyclonedds.xml ros_dds.env; do
  if cmp -s "$HERE/$f" "$HOME/$f"; then
    echo "$f: already up to date"
    continue
  fi
  if [ -e "$HOME/$f" ]; then
    cp -p "$HOME/$f" "$HOME/$f.bak"
    echo "$f: old version kept as ~/$f.bak"
  fi
  # Write in place: a running container has this file mounted and would keep the old inode.
  cat "$HERE/$f" > "$HOME/$f"
  echo "$f: installed"
done

for rc in .bashrc .zshrc; do
  if [ -f "$HOME/$rc" ] && ! grep -q 'ros_dds\.env' "$HOME/$rc"; then
    echo "~/$rc does not load the settings; add at its end: source \"\$HOME/ros_dds.env\""
  fi
done
echo "Restart the nodes and the hardware interface container to apply changes."
echo "auv-hardware-interface/.env must have: cyclonedds_config=$HOME/cyclonedds.xml"
