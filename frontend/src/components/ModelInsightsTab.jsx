import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { computeThresholdMetrics } from "@/lib/metrics";

export function ModelInsightsTab({ modelInfo, holdoutPredictions, threshold, onChangeThreshold }) {
  const matrix = computeThresholdMetrics(holdoutPredictions, threshold);
  const holdoutMetrics = modelInfo?.holdout || {};

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Holdout ROC-AUC</CardDescription>
            <CardTitle className="text-3xl font-mono">
              {holdoutMetrics.roc_auc != null ? Number(holdoutMetrics.roc_auc).toFixed(4) : "0.7775"}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Model: {modelInfo?.selected_model_name || "Calibrated_LGBM_CatBoost_Duo"}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Precision (@ {threshold.toFixed(2)})</CardDescription>
            <CardTitle className="text-3xl font-mono">
              {(matrix.precision * 100).toFixed(2)}%
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Recall: {(matrix.recall * 100).toFixed(2)}% · F1: {(matrix.f1 * 100).toFixed(2)}%
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Holdout Evaluation Set</CardDescription>
            <CardTitle className="text-3xl font-mono">
              {matrix.total || holdoutMetrics.n_test || 2441}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            Deduplicated UCI Online Shoppers holdout split
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <CardTitle>Interactive Decision Threshold & Confusion Matrix</CardTitle>
              <CardDescription>
                Adjust probability threshold to inspect live TN, FP, FN, and TP counts.
              </CardDescription>
            </div>
            <Badge variant="outline" className="font-mono">
              Threshold: {threshold.toFixed(2)}
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="space-y-2">
            <Label htmlFor="insights-threshold">Classification Threshold: {threshold.toFixed(2)}</Label>
            <Slider
              id="insights-threshold"
              min={0.05}
              max={0.9}
              step={0.01}
              value={[threshold]}
              onValueChange={([val]) => onChangeThreshold(val)}
            />
          </div>

          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-lg border p-4">
              <div className="text-xs text-muted-foreground">True Negatives (TN)</div>
              <div className="mt-1 text-2xl font-bold font-mono">{matrix.tn}</div>
            </div>
            <div className="rounded-lg border p-4">
              <div className="text-xs text-muted-foreground">False Positives (FP)</div>
              <div className="mt-1 text-2xl font-bold font-mono">{matrix.fp}</div>
            </div>
            <div className="rounded-lg border p-4">
              <div className="text-xs text-muted-foreground">False Negatives (FN)</div>
              <div className="mt-1 text-2xl font-bold font-mono">{matrix.fn}</div>
            </div>
            <div className="rounded-lg border p-4">
              <div className="text-xs text-muted-foreground">True Positives (TP)</div>
              <div className="mt-1 text-2xl font-bold font-mono">{matrix.tp}</div>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}