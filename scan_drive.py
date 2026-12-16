import re, subprocess, json

folders = {
    "labs": "1ryIq2mxpUpRgYQZK7eV0W5cLnjhgXVHh",
    "qa": "1cSa1WWp_Fr2UZLD3Iz2areVBsbMxLAMC",
    "cheat": "1EnzW9PzWKbur4q0p7dwO68q4oHe_R4cV",
    "nb": "11Ju-o3T1NEuoglKdZU8_rmKGF8pEyUBP",
}

out = {}
for k, fid in folders.items():
    h = subprocess.run(["curl", "-sL", "--max-time", "40",
                        "https://drive.google.com/drive/folders/" + fid],
                       capture_output=True, text=True).stdout
    # each entry looks like: data-id="ID" ... aria-label="NAME TYPE Shared"
    entries = re.findall(r'data-id="([A-Za-z0-9_-]{20,})"[^>]*?aria-label="([^"]+)"', h)
    if not entries:
        ids = list(dict.fromkeys(re.findall(r'data-id="([A-Za-z0-9_-]{20,})"', h)))
        names = re.findall(r'aria-label="([^"]+?)" data-ha', h)
        entries = list(zip(ids, names))
    seen = {}
    for i, n in entries:
        seen.setdefault(i, n)
    out[k] = [{"id": i, "label": n} for i, n in seen.items()]

print(json.dumps(out, indent=1, ensure_ascii=False))
