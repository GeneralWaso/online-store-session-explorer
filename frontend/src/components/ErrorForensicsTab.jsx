import { useEffect, useState } from "react";
import { Upload } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { apiClient } from "@/api/client";

export function ErrorForensicsTab({ onLoadIntoScorer }) {
  const [filter, setFilter] = useState("ALL");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    apiClient
      .getMisclassified(filter)
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err.message || "Failed to load misclassified examples.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [filter]);

  const examples = data?.examples || [];

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <CardTitle>Error Forensics (False Positives & False Negatives)</CardTitle>
            <CardDescription>
              Inspect holdout errors and load any session directly into the live scorer.
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            {["ALL", "FP", "FN"].map((type) => (
              <Button
                key={type}
                size="sm"
                variant={filter === type ? "default" : "outline"}
                onClick={() => setFilter(type)}
              >
                {type}
              </Button>
            ))}
          </div>
        </div>
      </CardHeader>

      <CardContent>
        {error && <p className="text-sm text-destructive">{error}</p>}
        {loading ? (
          <p className="text-sm text-muted-foreground">Loading error examples...</p>
        ) : (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Type</TableHead>
                  <TableHead>Actual</TableHead>
                  <TableHead>Prob</TableHead>
                  <TableHead>Month</TableHead>
                  <TableHead>ProductRelated</TableHead>
                  <TableHead>Duration (s)</TableHead>
                  <TableHead className="text-right">Action</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {examples.map((item, idx) => {
                  const features = item.features || item.session || item;
                  const prob = Number(item.probability ?? item.prob ?? 0);
                  return (
                    <TableRow key={item.id ?? idx}>
                      <TableCell>
                        <Badge variant={item.error_type === "FP" ? "destructive" : "secondary"}>
                          {item.error_type}
                        </Badge>
                      </TableCell>
                      <TableCell>{String(item.actual ?? item.y_true ?? "-")}</TableCell>
                      <TableCell className="font-mono">{(prob * 100).toFixed(1)}%</TableCell>
                      <TableCell>{features.Month ?? "-"}</TableCell>
                      <TableCell className="font-mono">{features.ProductRelated ?? "-"}</TableCell>
                      <TableCell className="font-mono">
                        {features.ProductRelated_Duration ?? "-"}
                      </TableCell>
                      <TableCell className="text-right">
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() => onLoadIntoScorer(features)}
                        >
                          <Upload className="mr-1.5 h-3.5 w-3.5" />
                          Load into Scorer
                        </Button>
                      </TableCell>
                    </TableRow>
                  );
                })}
                {examples.length === 0 && (
                  <TableRow>
                    <TableCell colSpan={7} className="text-center text-muted-foreground">
                      No examples match this filter.
                    </TableCell>
                  </TableRow>
                )}
              </TableBody>
            </Table>
          </div>
        )}
      </CardContent>
    </Card>
  );
}