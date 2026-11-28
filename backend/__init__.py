import sys

# Sous Windows, une sortie redirigée (fichier, pipe) utilise cp1252 : les émojis des
# print() feraient planter le programme. On remplace les caractères non affichables.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
