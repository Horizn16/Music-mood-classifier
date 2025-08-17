# Music Mood & Genre Classifier

This project is a deep learning pipeline for music mood and genre classification using audio files. It leverages advanced contrastive learning, CNN-Transformer hybrid models, and robust data augmentation to learn meaningful audio embeddings from music clips.

## Features
- **Contrastive Learning**: N-pair loss with hard negative mining and false negative masking for robust representation learning.
- **CNN-Transformer Hybrid**: Custom from-scratch model combining convolutional and transformer layers for music spectrograms.
- **Pretrained AST Support**: Option to use Audio Spectrogram Transformer (AST) for transfer learning.
- **Dynamic Data Augmentation**: Pitch shift, time stretch, reverb, EQ, noise, gain, and SpecAugment.
- **Consistent Spectrogram Dimensions**: All spectrograms are padded/truncated to fixed size for error-free batching.
- **Mixed Precision Training**: Fast and memory-efficient training with PyTorch AMP.
- **Comprehensive Training Utilities**: Early stopping, learning rate scheduling, temperature annealing, and detailed logging.

## Data
- Place your audio files (MP3, WAV, FLAC, etc.) in the `data/` directory.
- The code supports large music collections and automatically splits data for training and validation.

## Usage
1. **Install Requirements**
   - Python 3.8+
   - PyTorch, torchaudio, numpy, matplotlib, tqdm, and other dependencies (see notebook for details)

2. **Run the Notebook**
   - Open `new.ipynb` in VS Code or Jupyter.
   - Follow the notebook cells to:
     - Analyze your dataset
     - Train the from-scratch or AST-based model
     - Visualize training curves and embeddings
     - Evaluate and save models

3. **Custom Training**
   - Adjust hyperparameters, augmentations, or model architecture in the notebook/config as needed.

## File Structure
- `new.ipynb` — Main notebook with all code, training, and analysis
- `data/` — Directory for your music/audio files (use Kaggle for the data)
- `music_data.zip`, `deam_dataset/`, etc. — Example datasets (optional)
- `mover.py` — Utility script (if needed)

## Tips
- Ensure all audio files are valid and readable by torchaudio.
- For large datasets, training may take significant time and resources.
- GPU is highly recommended for training.

## Citation
If you use this codebase or models in your research, please cite appropriately.

---

**Author:** KKP

For questions or issues, please open an issue or contact the author.
