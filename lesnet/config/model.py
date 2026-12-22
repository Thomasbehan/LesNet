import os


class ModelConfig(object):
    """Released-model registry used by the web app and the model downloader.

    The triage training/inference hyperparameters live in lesnet.ml.config.PipelineConfig.
    """
    MODEL_DIRECTORY = 'models/'
    MODEL_URLS = {
        'M-0003':
            'https://github.com/Thomasbehan/LesNet/releases/download/0.0.3/skinvestigator_nano_40MB_91_38_acc.h5',
        'M-0015': 'https://github.com/Thomasbehan/LesNet/releases/download/0.1.5/skinvestigator-lg.h5',
        'M-0015s': 'https://github.com/Thomasbehan/LesNet/releases/download/0.1.5/skinvestigator-sm.tflite',
        'M-0031': 'https://github.com/Thomasbehan/LesNet/releases/download/0.3.1/LesNetM31.keras',
        'M-4s': 'https://github.com/Thomasbehan/LesNet/releases/download/4.1.0/LesNet.M-4s.keras',
        # 4.5.0 family (uploaded to the v4.5.0 release by the model-build automation).
        'M4.5s': 'https://github.com/Thomasbehan/LesNet/releases/download/v4.5.0/LesNet.M4.5s.keras',
        'M4.5m': 'https://github.com/Thomasbehan/LesNet/releases/download/v4.5.0/LesNet.M4.5m.keras',
        'M4.5L': 'https://github.com/Thomasbehan/LesNet/releases/download/v4.5.0/LesNet.M4.5L.keras',
        'M4.5XL': 'https://github.com/Thomasbehan/LesNet/releases/download/v4.5.0/LesNet.M4.5XL.keras',
    }

    # JEPA family (DINOv2 backbones, Apache-2.0) — self-contained tarballs holding the served ONNX
    # encoder plus the fitted heads. Served by /predict only when LESNET_JEPA_VARIANT asks for one.
    JEPA_RELEASE = 'v5.0.0'
    JEPA_SMALL_RELEASE = 'v5.1.0'      # small is re-released on its own when only its heads change
    JEPA_URLS = {
        'small': 'https://github.com/Thomasbehan/LesNet/releases/download/'
                 f'{JEPA_SMALL_RELEASE}/lesnet-jepa-small.tar.gz',
        'medium': f'https://github.com/Thomasbehan/LesNet/releases/download/{JEPA_RELEASE}/lesnet-jepa-medium.tar.gz',
        'large': f'https://github.com/Thomasbehan/LesNet/releases/download/{JEPA_RELEASE}/lesnet-jepa-large.tar.gz',
    }

    # Where the website sends a photo to be checked: '' is this same server. A static copy of the site, which never
    # sleeps, is built with LESNET_CHECK_AT set to the address of the server that does the checking.
    CHECK_AT = os.environ.get('LESNET_CHECK_AT', '')

    # LesNet's own network (lesnet/spot.py): the website's checker, /predict and the phone app all use it. The accuracy
    # figures shown in static/app/app.js belong to this version.
    SPOT_VERSION = 'spot-2'
    SPOT_FILES = ('heads.json', 'model.onnx', 'model.onnx.data')
    SPOT_URL = f'https://github.com/Thomasbehan/LesNet/releases/download/v5.3.0/lesnet-{SPOT_VERSION}.tar.gz'
