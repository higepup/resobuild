#!/bin/sh
# Link this clone's resobuild/ folder into Blender's add-ons folder (Linux / macOS).
#   tools/install_dev.sh 5.1
set -e
[ -n "$1" ] || { echo "usage: $0 <blender version, e.g. 5.1>"; exit 1; }
src="$(cd "$(dirname "$0")/.." && pwd)/resobuild"
case "$(uname)" in
  Darwin) addons="$HOME/Library/Application Support/Blender/$1/scripts/addons" ;;
  *)      addons="${XDG_CONFIG_HOME:-$HOME/.config}/blender/$1/scripts/addons" ;;
esac
mkdir -p "$addons"
if [ -e "$addons/resobuild" ] || [ -L "$addons/resobuild" ]; then
  echo "$addons/resobuild already exists"; exit 0
fi
ln -s "$src" "$addons/resobuild"
echo "Linked $addons/resobuild -> $src"
echo "Now enable 'ResoBuild' in Blender: Edit > Preferences > Add-ons."
