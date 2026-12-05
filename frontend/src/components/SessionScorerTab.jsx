import { useState } from "react";
import { AlertCircle, ArrowUpRight, ArrowDownRight, Sparkles, Zap } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Progress } from "@/components/ui/progress";
import { MONTHS, VISITOR_TYPES } from "@/lib/metrics";

const INT_FIELDS = [
  "Administrative",
  "Informational",
  "ProductRelated",
  "OperatingSystems",
  "Browser",
  "Region",
  "TrafficType",
];

const FLOAT_FIELDS = [
  "Administrative_Duration",
  "Informational_Duration",
  "ProductRelated_Duration",
  "SpecialDay",
];

export function SessionScorerTab({
  session,
  onChangeSession,
  threshold,
  onChangeThreshold,
  samples,
  onPredict,
  prediction,
  loading,
  error,
}) {
  const [selectedSampleId, setSelectedSampleId] = useState("");

  const handleSampleSelect = (sampleId) => {
    setSelectedSampleId(sampleId);
    const found = samples.find((s) => s.id === sampleId);
    if (found?.features) {
      onChangeSession(found.features);
      onPredict(found.features, threshold);
    }
  };

  const handleNumberChange = (key, rawValue) => {
    if (rawValue === "") {
      onChangeSession({ ...session, [key]: 0 });
      return;
    }
    const parsed = INT_FIELDS.includes(key) ? parseInt(rawValue, 10) : parseFloat(rawValue);
    if (!Number.isNaN(parsed)) {
      onChangeSession({ ...session, [key]: parsed });
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    onPredict(session, threshold);
  };

  const probPercent = prediction ? (prediction.purchase_likelihood * 100).toFixed(2) : "0.00";

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: 14-Feature Session Input Form */}
      <Card className="lg:col-span-7">
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Session Input (14 Features)</CardTitle>
              <CardDescription>
                Tier 2a live clickstream & session-start context (zero leaky features).
              </CardDescription>
            </div>
            {samples.length > 0 && (
              <div className="w-full sm:w-64">
                <Select value={selectedSampleId} onValueChange={handleSampleSelect}>
                  <SelectTrigger>
                    <SelectValue placeholder="Load preset sample..." />
                  </SelectTrigger>
                  <SelectContent>
                    {samples.map((sample) => (
                      <SelectItem key={sample.id} value={sample.id}>
                        {sample.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
          </div>
        </CardHeader>

        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-6">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="Administrative">Administrative (pages)</Label>
                <Input
                  id="Administrative"
                  type="number"
                  step="1"
                  value={session.Administrative}
                  onChange={(e) => handleNumberChange("Administrative", e.target.value)}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="Administrative_Duration">Administrative_Duration (sec)</Label>
                <Input
                  id="Administrative_Duration"
                  type="number"
                  step="any"
                  value={session.Administrative_Duration}
                  onChange={(e) => handleNumberChange("Administrative_Duration", e.target.value)}
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="Informational">Informational (pages)</Label>
                <Input
                  id="Informational"
                  type="number"
                  step="1"
                  value={session.Informational}
                  onChange={(e) => handleNumberChange("Informational", e.target.value)}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="Informational_Duration">Informational_Duration (sec)</Label>
                <Input
                  id="Informational_Duration"
                  type="number"
                  step="any"
                  value={session.Informational_Duration}
                  onChange={(e) => handleNumberChange("Informational_Duration", e.target.value)}
                />
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="ProductRelated">ProductRelated (pages)</Label>
                <Input
                  id="ProductRelated"
                  type="number"
                  step="1"
                  value={session.ProductRelated}
                  onChange={(e) => handleNumberChange("ProductRelated", e.target.value)}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="ProductRelated_Duration">ProductRelated_Duration (sec)</Label>
                <Input
                  id="ProductRelated_Duration"
                  type="number"
                  step="any"
                  value={session.ProductRelated_Duration}
                  onChange={(e) => handleNumberChange("ProductRelated_Duration", e.target.value)}
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="space-y-1.5">
                <Label htmlFor="SpecialDay">SpecialDay [0-1]</Label>
                <Input
                  id="SpecialDay"
                  type="number"
                  step="0.1"
                  value={session.SpecialDay}
                  onChange={(e) => handleNumberChange("SpecialDay", e.target.value)}
                />
              </div>

              <div className="space-y-1.5">
                <Label>Month</Label>
                <Select
                  value={session.Month}
                  onValueChange={(val) => onChangeSession({ ...session, Month: val })}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {MONTHS.map((m) => (
                      <SelectItem key={m} value={m}>
                        {m}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label>VisitorType</Label>
                <Select
                  value={session.VisitorType}
                  onValueChange={(val) => onChangeSession({ ...session, VisitorType: val })}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {VISITOR_TYPES.map((vt) => (
                      <SelectItem key={vt} value={vt}>
                        {vt}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              {["OperatingSystems", "Browser", "Region", "TrafficType"].map((field) => (
                <div key={field} className="space-y-1.5">
                  <Label htmlFor={field}>{field}</Label>
                  <Input
                    id={field}
                    type="number"
                    step="1"
                    value={session[field]}
                    onChange={(e) => handleNumberChange(field, e.target.value)}
                  />
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border p-3">
              <div className="flex items-center gap-3">
                <Switch
                  id="Weekend"
                  checked={Boolean(session.Weekend)}
                  onCheckedChange={(checked) => onChangeSession({ ...session, Weekend: checked })}
                />
                <Label htmlFor="Weekend" className="cursor-pointer">
                  Weekend Session
                </Label>
              </div>

              <div className="flex flex-1 items-center gap-3 sm:max-w-xs">
                <Label htmlFor="threshold-slider" className="whitespace-nowrap text-xs">
                  Threshold: {threshold.toFixed(2)}
                </Label>
                <Slider
                  id="threshold-slider"
                  min={0.05}
                  max={0.9}
                  step={0.01}
                  value={[threshold]}
                  onValueChange={([val]) => onChangeThreshold(val)}
                />
              </div>
            </div>

            {error && (
              <Alert variant="destructive">
                <AlertCircle className="h-4 w-4" />
                <AlertTitle>Validation / API Error</AlertTitle>
                <AlertDescription className="break-words">{error}</AlertDescription>
              </Alert>
            )}

            <Button type="submit" className="w-full" disabled={loading}>
              <Zap className="mr-2 h-4 w-4" />
              {loading ? "Scoring Session..." : "Score Session"}
            </Button>
          </form>
        </CardContent>
      </Card>

      {/* Right: Likelihood, Top Drivers & Counterfactual */}
      <div className="space-y-6 lg:col-span-5">
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <CardTitle>Purchase Likelihood</CardTitle>
              {prediction && (
                <Badge variant={prediction.predicted_purchase ? "default" : "secondary"}>
                  {prediction.predicted_purchase ? "Likely Buyer" : "Non-Buyer"} · {prediction.risk_band}
                </Badge>
              )}
            </div>
            <CardDescription>
              Calibrated probability vs. decision threshold ({threshold.toFixed(2)}).
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {prediction ? (
              <>
                <div className="flex items-baseline justify-between">
                  <span className="text-4xl font-bold tracking-tight">{probPercent}%</span>
                  <span className="text-xs text-muted-foreground">
                    Latency: {prediction.latency_ms} ms
                  </span>
                </div>
                <Progress value={Math.min(100, Math.max(0, prediction.purchase_likelihood * 100))} />
              </>
            ) : (
              <p className="text-sm text-muted-foreground">
                Pick a preset or click &ldquo;Score Session&rdquo; to compute calibrated purchase likelihood.
              </p>
            )}
          </CardContent>
        </Card>

        {prediction?.top_drivers?.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Top Drivers</CardTitle>
              <CardDescription>Primary signals shifting purchase probability.</CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              {prediction.top_drivers.map((driver, idx) => {
                const isUp = driver.direction === "up";
                return (
                  <div
                    key={`${driver.feature}-${idx}`}
                    className="flex items-start justify-between gap-3 rounded-lg border p-3"
                  >
                    <div className="space-y-1">
                      <div className="flex items-center gap-1.5 font-medium text-sm">
                        {isUp ? (
                          <ArrowUpRight className="h-4 w-4 text-emerald-600" />
                        ) : (
                          <ArrowDownRight className="h-4 w-4 text-rose-600" />
                        )}
                        <span>{driver.feature}</span>
                        <span className="text-xs text-muted-foreground">({String(driver.value)})</span>
                      </div>
                      {driver.description && (
                        <p className="text-xs text-muted-foreground">{driver.description}</p>
                      )}
                    </div>
                    <Badge variant="outline" className="shrink-0 font-mono">
                      {isUp ? "+" : ""}
                      {(driver.prob_impact * 100).toFixed(1)}%
                    </Badge>
                  </div>
                );
              })}
            </CardContent>
          </Card>
        )}

        {prediction?.counterfactual_hint && (
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Sparkles className="h-4 w-4" />
                Counterfactual Hint
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-sm">
              <p>{prediction.counterfactual_hint.message}</p>
              {prediction.counterfactual_hint.feature && (
                <p className="text-xs text-muted-foreground">
                  Feature: <span className="font-mono">{prediction.counterfactual_hint.feature}</span> ·
                  Current: <span className="font-mono">{String(prediction.counterfactual_hint.current_value)}</span> →
                  Target: <span className="font-mono">{String(prediction.counterfactual_hint.target_value)}</span>
                </p>
              )}
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}