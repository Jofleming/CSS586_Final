from pathlib import Path

def get_rfmid_paths(data_root):
    data_root = Path(data_root)
    return {
        "train_csv": data_root / "Training_Set" / "Training_Set" / "RFMiD_Training_Labels.csv",
        "val_csv": data_root / "Evaluation_Set" / "Evaluation_Set" / "RFMiD_Validation_Labels.csv",
        "test_csv": data_root / "Test_Set" / "Test_Set" / "RFMiD_Testing_Labels.csv",
        "train_img_dir": data_root / "Training_Set" / "Training_Set" / "Training",
        "val_img_dir": data_root / "Evaluation_Set" / "Evaluation_Set" / "Validation",
        "test_img_dir": data_root / "Test_Set" / "Test_Set" / "Test",
    }