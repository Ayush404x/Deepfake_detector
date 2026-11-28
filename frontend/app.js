const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const previewArea = document.getElementById('previewArea');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultArea = document.getElementById('resultArea');
const resultLabel = document.getElementById('resultLabel');
const demoNotice = document.getElementById('demoNotice');
const errorArea = document.getElementById('errorArea');
const modelStatus = document.getElementById('modelStatus');

let selectedImage = null;
let previewUrl = null;
let selectionVersion = 0;

imageInput.addEventListener('change', () => {
  if (imageInput.files.length) selectImage(imageInput.files[0]);
  imageInput.value = '';
});

uploadArea.addEventListener('dragover', (event) => {
  event.preventDefault();
  uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
uploadArea.addEventListener('drop', (event) => {
  event.preventDefault();
  uploadArea.classList.remove('dragover');
  if (event.dataTransfer.files.length) selectImage(event.dataTransfer.files[0]);
});

checkModelStatus();

async function checkModelStatus() {
  try {
    const response = await fetch('/health');
    const data = await response.json();
    modelStatus.classList.remove('ready', 'demo', 'unavailable');
    if (!data.modelLoaded) {
      modelStatus.classList.add('unavailable');
      modelStatus.lastChild.textContent = 'Model unavailable';
    } else if (data.demoCheckpoint) {
      modelStatus.classList.add('demo');
      modelStatus.lastChild.textContent = 'Untrained demo model';
    } else {
      modelStatus.classList.add('ready');
      modelStatus.lastChild.textContent = 'Model ready';
    }
  } catch {
    modelStatus.classList.remove('ready', 'demo');
    modelStatus.classList.add('unavailable');
    modelStatus.lastChild.textContent = 'Model status unavailable';
  }
}

function selectImage(file) {
  const version = ++selectionVersion;
  selectedImage = null;
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<span>Check this image</span><span class="button-arrow" aria-hidden="true">→</span>';
  resultArea.hidden = true;
  errorArea.textContent = '';
  uploadArea.querySelectorAll('.preview-image').forEach((image) => image.remove());
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewArea.textContent = 'Drop your image here';

  const allowedTypes = ['image/jpeg', 'image/png', 'image/webp'];
  const allowedExtension = /\.(jpe?g|png|webp)$/i.test(file.name);
  if ((file.type && !allowedTypes.includes(file.type)) || !allowedExtension) {
    errorArea.textContent = 'Choose a JPEG, PNG, or WebP image.';
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    errorArea.textContent = 'Image exceeds the 10 MB limit.';
    return;
  }

  const preview = new Image();
  preview.alt = 'Selected image preview';
  preview.onload = () => {
    if (version !== selectionVersion) return;
    if (preview.naturalWidth * preview.naturalHeight > 25_000_000) {
      errorArea.textContent = 'Image exceeds the 25 megapixel limit.';
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
      return;
    }
    preview.className = 'preview-image';
    selectedImage = file;
    previewArea.textContent = file.name;
    uploadArea.insertBefore(preview, previewArea);
    analyzeBtn.disabled = false;
  };
  preview.onerror = () => {
    if (version !== selectionVersion) return;
    errorArea.textContent = 'Could not preview the file. Choose a JPEG, PNG, or WebP image.';
  };
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
}

analyzeBtn.addEventListener('click', async () => {
  if (!selectedImage) return;
  const version = selectionVersion;
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<span>Checking image…</span>';
  resultArea.hidden = true;
  errorArea.textContent = '';

  try {
    const formData = new FormData();
    formData.append('image', selectedImage);
    const response = await fetch('/analyze/image', { method: 'POST', body: formData });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(typeof data.detail === 'string' ? data.detail : 'Analysis failed. Please try again.');
    }
    if (version !== selectionVersion) return;
    resultLabel.className = `result-label ${data.prediction.toLowerCase()}`;
    resultLabel.textContent = data.prediction;
    demoNotice.hidden = !data.demoCheckpoint;
    resultArea.hidden = false;
  } catch (error) {
    if (version === selectionVersion) errorArea.textContent = error.message;
  } finally {
    if (version === selectionVersion) {
      analyzeBtn.disabled = false;
      analyzeBtn.innerHTML = '<span>Check this image</span><span class="button-arrow" aria-hidden="true">→</span>';
    }
  }
});
