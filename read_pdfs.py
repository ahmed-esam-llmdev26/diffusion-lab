import subprocess, glob, os
for f in sorted(glob.glob('/home/sandbox/dl/materials-src/*.pdf')):
    t = subprocess.run(['pdftotext', '-q', f, '-'], capture_output=True, text=True).stdout
    print('=== ' + os.path.basename(f) + '  pages/chars: ' + str(len(t)))
    print(t[:1800])
    print()
