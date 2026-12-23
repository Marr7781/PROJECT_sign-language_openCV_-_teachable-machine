import h5py

path = "model/keras_model.h5"
f = h5py.File(path, mode="r+")
cfg = f.attrs.get("model_config")

if isinstance(cfg, bytes):
    cfg = cfg.decode("utf-8")

if '"groups": 1,' in cfg:
    cfg = cfg.replace('"groups": 1,', '')
    f.attrs.modify("model_config", cfg)
    print("groups dihapus, model sudah dibersihkan")
else:
    print("tidak ada groups, tidak perlu diubah")

f.flush()
f.close()