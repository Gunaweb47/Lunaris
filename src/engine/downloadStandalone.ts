const STANDALONE_ASSET_URLS = ['/lunaris-standalone.txt', './lunaris-standalone.txt'];

export async function downloadStandaloneHtml(fileName = 'LUNARIS.html'): Promise<void> {
  let lastError: Error | null = null;

  for (const url of STANDALONE_ASSET_URLS) {
    try {
      const resp = await fetch(url, {
        method: 'GET',
        credentials: 'include',
        cache: 'no-cache',
        headers: {
          Accept: 'text/plain,*/*;q=0.8',
        },
      });

      if (!resp.ok) {
        lastError = new Error(`Download failed (${resp.status}).`);
        continue;
      }

      const htmlText = await resp.text();
      const head = htmlText.trimStart().slice(0, 120).toLowerCase();
      if (!head.startsWith('<!doctype html>')) {
        lastError = new Error(
          'Received an unexpected response instead of the standalone LUNARIS bundle.'
        );
        continue;
      }

      if (htmlText.includes('Action required to load your app') && htmlText.length < 50_000) {
        lastError = new Error(
          'The preview proxy intercepted the file request. Please reload the app and try again.'
        );
        continue;
      }

      const blob = new Blob([htmlText], { type: 'text/html;charset=utf-8' });
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = fileName;
      link.rel = 'noopener';
      link.style.display = 'none';
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);

      window.setTimeout(() => {
        URL.revokeObjectURL(blobUrl);
      }, 4000);
      return;
    } catch (err) {
      lastError = err instanceof Error ? err : new Error('Could not download standalone HTML.');
    }
  }

  throw lastError ?? new Error('Could not download standalone HTML.');
}
