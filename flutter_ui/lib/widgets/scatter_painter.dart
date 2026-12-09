import 'dart:math' as math;
import 'package:flutter/material.dart';

class ScatterPlot extends StatelessWidget {
  final List<List<double>> scores;
  final List<String> names;
  final List<String> labels;
  final String xLabel;
  final String yLabel;

  const ScatterPlot({
    super.key,
    required this.scores,
    required this.names,
    required this.labels,
    this.xLabel = 'Dim 1',
    this.yLabel = 'Dim 2',
  });

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      painter: _ScatterPainter(
        scores: scores,
        names: names,
        labels: labels,
        xLabel: xLabel,
        yLabel: yLabel,
      ),
      size: Size.infinite,
    );
  }
}

class _ScatterPainter extends CustomPainter {
  final List<List<double>> scores;
  final List<String> names;
  final List<String> labels;
  final String xLabel;
  final String yLabel;

  static const _palette = [
    Color(0xFFFF8200),
    Color(0xFF38BDF8),
    Color(0xFF2DD4BF),
    Color(0xFFF472B6),
    Color(0xFFA78BFA),
    Color(0xFFFACC15),
  ];

  _ScatterPainter({
    required this.scores,
    required this.names,
    required this.labels,
    required this.xLabel,
    required this.yLabel,
  });

  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawRect(Offset.zero & size, Paint()..color = const Color(0xFF0F172A));
    const pad = 42.0;
    final w = math.max(1.0, size.width - pad * 2);
    final h = math.max(1.0, size.height - pad * 2);
    final rect = Rect.fromLTWH(pad, pad, w, h);

    canvas.drawRect(
      rect,
      Paint()
        ..color = const Color(0xFF475569)
        ..style = PaintingStyle.stroke,
    );

    if (scores.isEmpty || scores.first.length < 2) {
      _text(canvas, 'Need at least 2 components', Offset(pad + 12, pad + 12), Colors.white54);
      return;
    }

    double minX = double.infinity, maxX = -double.infinity;
    double minY = double.infinity, maxY = -double.infinity;
    for (final row in scores) {
      if (row[0] < minX) minX = row[0];
      if (row[0] > maxX) maxX = row[0];
      if (row[1] < minY) minY = row[1];
      if (row[1] > maxY) maxY = row[1];
    }
    final dx = math.max(1e-6, maxX - minX);
    final dy = math.max(1e-6, maxY - minY);
    minX -= dx * 0.1;
    maxX += dx * 0.1;
    minY -= dy * 0.1;
    maxY += dy * 0.1;

    final uniqueLabels = <String>[];
    for (final l in labels) {
      final key = l.isEmpty ? 'unlabeled' : l;
      if (!uniqueLabels.contains(key)) uniqueLabels.add(key);
    }

    for (int i = 0; i < scores.length; i++) {
      final lbl = (i < labels.length && labels[i].isNotEmpty) ? labels[i] : 'unlabeled';
      final color = _palette[uniqueLabels.indexOf(lbl) % _palette.length];
      final x = pad + ((scores[i][0] - minX) / (maxX - minX)) * w;
      final y = pad + h - ((scores[i][1] - minY) / (maxY - minY)) * h;
      canvas.drawCircle(Offset(x, y), 5, Paint()..color = color);
      final name = i < names.length ? names[i] : '';
      _text(canvas, name, Offset(x + 6, y - 6), Colors.white70, size: 9.5);
    }

    _text(canvas, xLabel, Offset(pad + w / 2 - 20, pad + h + 10), Colors.white70, size: 11);
    _text(canvas, yLabel, Offset(8, pad + 4), Colors.white70, size: 11);
  }

  void _text(Canvas canvas, String s, Offset o, Color c, {double size = 10}) {
    final tp = TextPainter(
      text: TextSpan(text: s, style: TextStyle(color: c, fontSize: size)),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, o);
  }

  @override
  bool shouldRepaint(covariant _ScatterPainter old) => old.scores != scores || old.labels != labels;
}
