import { useCallback, useEffect, useState } from "react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { apiClient } from "@/api/client";
import { DEFAULT_SESSION } from "@/lib/metrics";
import { SessionScorerTab } from "@/components/SessionScorerTab";
import { ErrorForensicsTab } from "@/components/ErrorForensicsTab";
import { ModelInsightsTab } from "@/components/ModelInsightsTab";

export function App() {
  const [activeTab, setActiveTab] = useState("scorer");
  const [session, setSession] = useState(DEFAULT_SESSION);
  const [threshold, setThreshold] = useState(0.22);
  const [samples, setSamples] = useState([]);
  const [prediction, setPrediction] = useState(null);
  const [loadingPredict, setLoadingPredict] = useState(false);
  const [predictError, setPredictError] = useState("");
  const [modelInfo, setModelInfo] = useState(null);
  const [holdoutPredictions, setHoldoutPredictions] = useState([]);
  const [apiHealthy, setApiHealthy] = useState(false);

  const runPrediction = useCallback(async (targetSession, targetThreshold) => {
    setLoadingPredict(true);
    setPredictError("");
    try {
      const res = await apiClient.predictSession(targetSession, targetThreshold);
      setPrediction(res);
    } catch (err) {
      setPredictError(err.message || "Prediction request failed.");
    } finally {
      setLoadingPredict(false);
    }
  }, []);

  useEffect(() => {
    apiClient
      .getHealth()
      .then((h) => {
        setApiHealthy(Boolean(h?.model_loaded));
        if (typeof h?.default_threshold === "number") {
          setThreshold(h.default_threshold);
        }
      })
      .catch(() => setApiHealthy(false));

    apiClient
      .getSamples()
      .then((data) => setSamples(data?.samples || []))
      .catch(() => setSamples([]));

    apiClient
      .getModelInfo()
      .then((info) => setModelInfo(info))
      .catch(() => setModelInfo(null));

    apiClient
      .getHoldoutPredictions()
      .then((data) => setHoldoutPredictions(data?.predictions || []))
      .catch(() => setHoldoutPredictions([]));
  }, []);

  const handleLoadIntoScorer = (features) => {
    const merged = { ...DEFAULT_SESSION, ...features };
    setSession(merged);
    setActiveTab("scorer");
    runPrediction(merged, threshold);
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4">
          <div>
            <h1 className="text-xl font-semibold tracking-tight">Online Store Session Explorer</h1>
            <p className="text-xs text-muted-foreground">
              Tier 2a calibrated session purchase classifier & error forensics
            </p>
          </div>
          <Badge variant={apiHealthy ? "default" : "secondary"}>
            {apiHealthy ? "API Connected" : "API Offline"}
          </Badge>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6">
        <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-6">
          <TabsList>
            <TabsTrigger value="scorer">Session Scorer</TabsTrigger>
            <TabsTrigger value="forensics">Error Forensics</TabsTrigger>
            <TabsTrigger value="insights">Model Insights</TabsTrigger>
          </TabsList>

          <TabsContent value="scorer">
            <SessionScorerTab
              session={session}
              onChangeSession={setSession}
              threshold={threshold}
              onChangeThreshold={setThreshold}
              samples={samples}
              onPredict={runPrediction}
              prediction={prediction}
              loading={loadingPredict}
              error={predictError}
            />
          </TabsContent>

          <TabsContent value="forensics">
            <ErrorForensicsTab onLoadIntoScorer={handleLoadIntoScorer} />
          </TabsContent>

          <TabsContent value="insights">
            <ModelInsightsTab
              modelInfo={modelInfo}
              holdoutPredictions={holdoutPredictions}
              threshold={threshold}
              onChangeThreshold={setThreshold}
            />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}

export default App;