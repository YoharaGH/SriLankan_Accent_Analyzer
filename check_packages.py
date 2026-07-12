mods = ['sounddevice','scipy','numpy','librosa','matplotlib']
for m in mods:
    try:
        mod = __import__(m)
        ver = getattr(mod, '__version__', 'unknown')
        print(f'{m}: OK {ver}')
    except Exception as e:
        print(f'{m}: ERROR {e}')