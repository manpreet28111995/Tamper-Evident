import sys, zipfile, collections, os
root = sys.argv[1]
for n in ["wiki","text2img","inpainting","insight"]:
    z = zipfile.ZipFile(os.path.join(root, n + ".zip"))
    bad = z.testzip()
    names = [i for i in z.infolist() if not i.is_dir()]
    ext = collections.Counter(os.path.splitext(i.filename)[1].lower() for i in names)
    tops = collections.Counter(i.filename.split("/")[0] for i in names)
    sub = collections.Counter("/".join(i.filename.split("/")[:2]) for i in names)
    print(n, "files", len(names), "testzip", bad, dict(ext), "top", dict(tops), "n_sub", len(sub))
    print("  sample", [i.filename for i in names[:3]])
