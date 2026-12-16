import subprocess, os

files = {
    "NTI_Diffusion_Models_Student_Lab_Sheet_Ahmed_Essam.pdf": "10HENFN5oW1WKuWDiiRy0GzFDo7aGeWLd",
    "NTI_Diffusion_Models_Student_Lab_Sheet_Ahmed_Essam.docx": "1_7pxi5wIJ1KnNa_PLwm3QLBjSWAU1B5-",
    "NTI_Diffusion_Models_Interview_QA_Bank_Ahmed_Essam.pdf": "1J9s6E8J91Acnze-BX63EEVeNoQNfGY38",
    "NTI_Diffusion_Models_Interview_QA_Bank_Ahmed_Essam.docx": "1j5QIwoCmMX6B2OPYsTJHrFAhS4F0oNmc",
    "NTI_Diffusion_Models_Cheat_Sheet_Ahmed_Essam.pdf": "1_CL6dZRn1iDX22s37C0qhRBMg1hF7GR8",
    "NTI_Diffusion_Models_Cheat_Sheet_Ahmed_Essam.docx": "1dIbnG6Q3JNLN14YrrCM8yqV3sLz2OPMR",
    "01_Diffusion_From_Scratch_NTI_Ahmed_Essam.ipynb": "1vN_HfyDV1MlqBt5tqzMOzuafVpGwzb7Z",
    "02_Stable_Diffusion_Practical_NTI_Ahmed_Essam_English.ipynb": "1gpGR2TGR4U0cEOQJ0DTfzTYnA1vGk71B",
    "02_Stable_Diffusion_Practical_NTI_Ahmed_Essam.ipynb": "1p2-2UfP4r-JRTvh7y63mzpmZqb5r0DJH",
    "03_Img2Img_Inpainting_ControlNet_NTI_Ahmed_Essam.ipynb": "1CeVW7G2tccwvZx4oL8Sb3hy7_wilBrNC",
}

os.makedirs("/home/sandbox/dl/materials-src", exist_ok=True)
for name, fid in files.items():
    dest = os.path.join("/home/sandbox/dl/materials-src", name)
    url = "https://drive.usercontent.google.com/download?id=%s&export=download&confirm=t" % fid
    r = subprocess.run(["curl", "-sL", "--max-time", "120", "-o", dest, url], capture_output=True, text=True)
    size = os.path.getsize(dest) if os.path.exists(dest) else 0
    head = open(dest, "rb").read(8) if size else b""
    print("%-70s %9d %s" % (name, size, head[:4]))
