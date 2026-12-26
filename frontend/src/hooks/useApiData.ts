import { useCallback, useEffect, useState } from 'react';
import { ApiClientError, clearApiCache } from '../api/client';

export interface AsyncState<T> {
  data: T | null;
  loading: boolean;
  error: ApiClientError | null;
  retry: () => void;
}

export function useApiData<T>(fetcher: (signal: AbortSignal) => Promise<T>, deps: unknown[] = []): AsyncState<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<ApiClientError | null>(null);
  const [nonce, setNonce] = useState<number>(0);

  const retry = useCallback(() => {
    clearApiCache();
    setNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    fetcher(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setData(res);
          setLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        if (err instanceof ApiClientError) {
          setError(err);
        } else {
          setError(new ApiClientError(0, 'unknown_error', 'Unexpected error loading API data.'));
        }
        setLoading(false);
      });
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nonce, ...deps]);

  return { data, loading, error, retry };
}
