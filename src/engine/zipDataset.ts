import JSZip from 'jszip';

export const SUPPORTED_IMAGE_RE = /\.(png|jpe?g|webp|bmp|tiff?)$/i;
export const ZIP_FILE_RE = /\.zip$/i;

function mimeFromName(name: string): string {
  const lower = name.toLowerCase();
  if (lower.endsWith('.png')) return 'image/png';
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
  if (lower.endsWith('.webp')) return 'image/webp';
  if (lower.endsWith('.bmp')) return 'image/bmp';
  if (lower.endsWith('.tif') || lower.endsWith('.tiff')) return 'image/tiff';
  return 'application/octet-stream';
}

function shouldSkipZipEntry(path: string): boolean {
  const parts = path.split('/');
  const base = parts[parts.length - 1] ?? '';
  if (!base) return true;
  if (parts.some((p) => p === '__MACOSX')) return true;
  if (base.startsWith('._') || base === '.DS_Store') return true;
  return false;
}

export interface ExtractedZipResult {
  files: File[];
  skippedCount: number;
  zipName: string;
}

export async function extractImagesFromZip(zipFile: File): Promise<ExtractedZipResult> {
  const arrayBuffer = await zipFile.arrayBuffer();
  const zip = await JSZip.loadAsync(arrayBuffer);

  const files: File[] = [];
  let skippedCount = 0;

  const entryPaths = Object.keys(zip.files).sort((a, b) => a.localeCompare(b));
  for (const path of entryPaths) {
    const entry = zip.files[path];
    if (entry.dir) continue;
    if (shouldSkipZipEntry(path)) continue;

    const baseName = path.split('/').pop() ?? path;
    if (!SUPPORTED_IMAGE_RE.test(baseName)) {
      skippedCount++;
      continue;
    }

    const blob = await entry.async('blob');
    if (blob.size === 0) {
      skippedCount++;
      continue;
    }

    const typedBlob = blob.type ? blob : blob.slice(0, blob.size, mimeFromName(baseName));
    files.push(new File([typedBlob], baseName, { type: typedBlob.type || mimeFromName(baseName) }));
  }

  return {
    files,
    skippedCount,
    zipName: zipFile.name,
  };
}
