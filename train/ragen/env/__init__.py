from .refusal_calibration.env import RefusalCalibrationEnv
from .refusal_calibration.config import RefusalCalibrationConfig
from .alphaalign.env import AlphaAlignEnv
from .alphaalign.config import AlphaAlignConfig


REGISTERED_ENVS = {
    'refusal_calibration': RefusalCalibrationEnv,
    'alphaalign': AlphaAlignEnv,
}

REGISTERED_ENV_CONFIGS = {
    'refusal_calibration': RefusalCalibrationConfig,
    'alphaalign': AlphaAlignConfig,
}
