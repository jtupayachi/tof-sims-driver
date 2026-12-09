import 'dart:math' as math;
import 'package:flutter/material.dart';

class SpectrumChart extends StatelessWidget {
  final List<double> intensities;
  final double x0;
  final double dx;
  final double minMz;
  final double maxMz;
  final List<Map<String, dynamic>> truePeaks;
  final List<Map<String, dynamic>> userPeaks;
  final bool showTruePeaks;
  final bool showUserPeaks;

  const SpectrumChart({
    super.key,
    required this.intensities,
    required this.x0,
    required this.dx,
    required this.minMz,
    required this.maxMz,
    this.truePeaks = const [],
    this.userPeaks = const [],
    this.showTruePeaks = true,
    this.showUserPeaks = true,
  });

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      painter: _SpectrumPainter(
        intensities: intensities,
        x0: x0,
        dx: dx,
        minMz: minMz,
        maxMz: maxMz,
        truePeaks: showTruePeaks ? truePeaks : const [],
        userPeaks: showUserPeaks ? userPeaks : const [],
      ),
      size: Size.infinite,
    );
  }
}

class _SpectrumPainter extends CustomPainter {
  final List<double> intensities;
  final double x0;
  final double dx;
  final double minMz;
  final double maxMz;
  final List<Map<String, dynamic>> truePeaks;
  final List<Map<String, dynamic>> userPeaks;

  _SpectrumPainter({
    required this.intensities,
    required this.x0,
    required this.dx,
    required this.minMz,
    required this.maxMz,
    required this.truePeaks,
    required this.userPeaks,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final bgPaint = Paint()..color = const Color(0xFF0F172A);
    canvas.drawRect(Offset.zero & size, bgPaint);

    const padLeft = 54.0;
    const padRight = 16.0;
    const padTop = 16.0;
    const padBottom = 30.0;
    final plotW = math.max(1.0, size.width - padLeft - padRight);
    final plotH = math.max(1.0, size.height - padTop - padBottom);
    final plotRect = Rect.fromLTWH(padLeft, padTop, plotW, plotH);

    final gridPaint = Paint()
      ..color = const Color(0xFF1E293B)
      ..strokeWidth = 1;
    for (int i = 0; i <= 4; i++) {
      final y = padTop + plotH * (i / 4);
      canvas.drawLine(Offset(padLeft, y), Offset(padLeft + plotW, y), gridPaint);
    }

    if (intensities.isEmpty || dx <= 0 || maxMz <= minMz) {
      _drawText(canvas, 'No spectrum loaded', Offset(padLeft + 12, padTop + 12), Colors.white54);
      return;
    }

    final startIdx = math.max(0, ((minMz - x0) / dx).floor());
    final endIdx = math.min(intensities.length - 1, ((maxMz - x0) / dx).ceil());
    double maxVal = 1.0;
    for (int i = startIdx; i <= endIdx; i++) {
      if (intensities[i] > maxVal) maxVal = intensities[i];
    }

    // Draw peak highlights
    void drawPeakWindows(List<Map<String, dynamic>> peaks, Color color) {
      final fill = Paint()..color = color.withValues(alpha: 0.16);
      final line = Paint()
        ..color = color.withValues(alpha: 0.75)
        ..strokeWidth = 1;
      for (final p in peaks) {
        final lo = (p['lo'] as num?)?.toDouble() ?? 0;
        final hi = (p['hi'] as num?)?.toDouble() ?? 0;
        if (hi < minMz || lo > maxMz) continue;
        final x1 = padLeft + ((lo.clamp(minMz, maxMz) - minMz) / (maxMz - minMz)) * plotW;
        final x2 = padLeft + ((hi.clamp(minMz, maxMz) - minMz) / (maxMz - minMz)) * plotW;
        canvas.drawRect(Rect.fromLTRB(x1, padTop, math.max(x1 + 1.5, x2), padTop + plotH), fill);
        canvas.drawLine(Offset(x1, padTop), Offset(x1, padTop + plotH), line);
      }
    }

    drawPeakWindows(truePeaks, const Color(0xFF2DD4BF));
    drawPeakWindows(userPeaks, const Color(0xFFFF8200));

    // Downsample to pixel columns for crisp rendering
    final path = Path();
    final cols = plotW.ceil();
    bool started = false;
    for (int c = 0; c < cols; c++) {
      final m0 = minMz + (c / cols) * (maxMz - minMz);
      final m1 = minMz + ((c + 1) / cols) * (maxMz - minMz);
      final i0 = math.max(0, ((m0 - x0) / dx).floor());
      final i1 = math.min(intensities.length - 1, ((m1 - x0) / dx).ceil());
      double peak = 0;
      for (int i = i0; i <= i1; i++) {
        if (intensities[i] > peak) peak = intensities[i];
      }
      final x = padLeft + c.toDouble();
      final y = padTop + plotH - (peak / maxVal) * plotH;
      if (!started) {
        path.moveTo(x, padTop + plotH);
        path.lineTo(x, y);
        started = true;
      } else {
        path.lineTo(x, y);
      }
    }
    path.lineTo(padLeft + plotW, padTop + plotH);

    final specPaint = Paint()
      ..color = const Color(0xFF38BDF8)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.25;
    canvas.drawPath(path, specPaint);

    // Axes border and labels
    final axisPaint = Paint()
      ..color = const Color(0xFF475569)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    canvas.drawRect(plotRect, axisPaint);

    _drawText(canvas, maxVal.toStringAsFixed(0), Offset(6, padTop - 2), Colors.white70, size: 10);
    _drawText(canvas, '0', Offset(32, padTop + plotH - 8), Colors.white70, size: 10);
    for (int i = 0; i <= 4; i++) {
      final mz = minMz + (maxMz - minMz) * (i / 4);
      final x = padLeft + plotW * (i / 4) - 12;
      _drawText(canvas, mz.toStringAsFixed(1), Offset(x, padTop + plotH + 6), Colors.white70, size: 10);
    }
  }

  void _drawText(Canvas canvas, String text, Offset offset, Color color, {double size = 11}) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: TextStyle(color: color, fontSize: size)),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, offset);
  }

  @override
  bool shouldRepaint(covariant _SpectrumPainter old) =>
      old.intensities != intensities ||
      old.minMz != minMz ||
      old.maxMz != maxMz ||
      old.truePeaks != truePeaks ||
      old.userPeaks != userPeaks;
}
