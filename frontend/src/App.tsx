import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { benchqaApi } from './api/client';
import { ErrorBoundary } from './components/ErrorBoundary';
import { LoadingState } from './components/FeedbackStates';
import { useApiData } from './hooks/useApiData';
import { DashboardLayout } from './layouts/DashboardLayout';

const OverviewPage = lazy(() =>
  import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage })),
);
const RetrievalComparisonPage = lazy(() =>
  import('./pages/RetrievalComparisonPage').then((m) => ({ default: m.RetrievalComparisonPage })),
);
const ChunkingAnalysisPage = lazy(() =>
  import('./pages/ChunkingAnalysisPage').then((m) => ({ default: m.ChunkingAnalysisPage })),
);
const EmbeddingsEfficiencyPage = lazy(() =>
  import('./pages/EmbeddingsEfficiencyPage').then((m) => ({ default: m.EmbeddingsEfficiencyPage })),
);
const HumanValidationPage = lazy(() =>
  import('./pages/HumanValidationPage').then((m) => ({ default: m.HumanValidationPage })),
);
const EndToEndExperimentsPage = lazy(() =>
  import('./pages/EndToEndExperimentsPage').then((m) => ({ default: m.EndToEndExperimentsPage })),
);
const SandboxPage = lazy(() =>
  import('./pages/SandboxPage').then((m) => ({ default: m.SandboxPage })),
);
const ReportsGalleryPage = lazy(() =>
  import('./pages/ReportsGalleryPage').then((m) => ({ default: m.ReportsGalleryPage })),
);

function AppShell() {
  const healthQ = useApiData((s) => benchqaApi.getHealth(s));
  return (
    <DashboardLayout health={healthQ.data} healthError={Boolean(healthQ.error)}>
      <ErrorBoundary>
        <Suspense fallback={<LoadingState message="Loading dashboard view…" />}>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/retrieval" element={<RetrievalComparisonPage />} />
            <Route path="/chunking" element={<ChunkingAnalysisPage />} />
            <Route path="/embeddings" element={<EmbeddingsEfficiencyPage />} />
            <Route path="/validation" element={<HumanValidationPage />} />
            <Route path="/experiments" element={<EndToEndExperimentsPage />} />
            <Route path="/sandbox" element={<SandboxPage />} />
            <Route path="/reports" element={<ReportsGalleryPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </ErrorBoundary>
    </DashboardLayout>
  );
}

export default function App() {
  return (
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <AppShell />
    </BrowserRouter>
  );
}
