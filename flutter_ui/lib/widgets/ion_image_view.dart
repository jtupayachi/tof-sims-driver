import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import '../api_client.dart';

class IonImageView extends StatefulWidget {
  final IonImageData? imageData;
  final List<int>? selectedRoi;
  final ValueChanged<List<int>?> onRoiChanged;

  const IonImageView({
    super.key,
    required this.imageData,
    required this.selectedRoi,
    required this.onRoiChanged,
  });

  @override
  State<IonImageView> createState() => _IonImageViewState();
}

class _IonImageViewState extends State<IonImageView> {
  ui.Image? _uiImage;
  Offset? _dragStart;
  Offset? _dragCurrent;

  @override
  void didUpdateWidget(covariant IonImageView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.imageData != widget.imageData) {
      _rebuildImage();
    }
  }

  @override
  void initState() {
    super.initState();
    _rebuildImage();
  }

  Future<void> _rebuildImage() async {
    final data = widget.imageData;
    if (data == null || data.width <= 0 || data.height <= 0) {
      if (mounted) setState(() => _uiImage = null);
      return;
    }
    int maxVal = 1;
    for (final v in data.counts) {
      if (v > maxVal) maxVal = v;
    }
    final rgba = Uint8List(data.width * data.height * 4);
    for (int i = 0; i < data.counts.length; i++) {
      final t = math.sqrt(data.counts[i] / maxVal);
      // Warm inferno-like ramp
      final r = (t * 255).clamp(0, 255).toInt();
      final g = (math.pow(t, 1.5) * 190).clamp(0, 255).toInt();
      final b = ((1.0 - t) * 40 + (t > 0.85 ? (t - 0.85) * 900 : 0)).clamp(0, 255).toInt();
      rgba[i * 4] = r;
      rgba[i * 4 + 1] = g;
      rgba[i * 4 + 2] = b;
      rgba[i * 4 + 3] = 255;
    }
    final completer = Completer<ui.Image>();
    ui.decodeImageFromPixels(rgba, data.width, data.height, ui.PixelFormat.rgba8888, completer.complete);
    final img = await completer.future;
    if (mounted) setState(() => _uiImage = img);
  }

  List<int>? _boxFromOffsets(Offset a, Offset b, Size size) {
    final data = widget.imageData;
    if (data == null || size.width <= 0 || size.height <= 0) return null;
    final x0 = ((math.min(a.dx, b.dx) / size.width) * data.width).floor().clamp(0, data.width - 1);
    final y0 = ((math.min(a.dy, b.dy) / size.height) * data.height).floor().clamp(0, data.height - 1);
    final x1 = ((math.max(a.dx, b.dx) / size.width) * data.width).floor().clamp(0, data.width - 1);
    final y1 = ((math.max(a.dy, b.dy) / size.height) * data.height).floor().clamp(0, data.height - 1);
    return [x0, y0, x1, y1];
  }

  @override
  Widget build(BuildContext context) {
    if (_uiImage == null) {
      return const ColoredBox(
        color: Color(0xFF0F172A),
        child: Center(child: Text('No 2D image', style: TextStyle(color: Colors.white54))),
      );
    }
    return LayoutBuilder(
      builder: (context, constraints) {
        final size = Size(constraints.maxWidth, constraints.maxHeight);
        return GestureDetector(
          onPanStart: (d) => setState(() {
            _dragStart = d.localPosition;
            _dragCurrent = d.localPosition;
          }),
          onPanUpdate: (d) => setState(() => _dragCurrent = d.localPosition),
          onPanEnd: (_) {
            if (_dragStart != null && _dragCurrent != null) {
              final box = _boxFromOffsets(_dragStart!, _dragCurrent!, size);
              widget.onRoiChanged(box);
            }
            setState(() {
              _dragStart = null;
              _dragCurrent = null;
            });
          },
          onDoubleTap: () => widget.onRoiChanged(null),
          child: CustomPaint(
            painter: _IonImagePainter(
              image: _uiImage!,
              imgW: widget.imageData!.width,
              imgH: widget.imageData!.height,
              roi: widget.selectedRoi,
              dragStart: _dragStart,
              dragCurrent: _dragCurrent,
            ),
            size: size,
          ),
        );
      },
    );
  }
}

class _IonImagePainter extends CustomPainter {
  final ui.Image image;
  final int imgW;
  final int imgH;
  final List<int>? roi;
  final Offset? dragStart;
  final Offset? dragCurrent;

  _IonImagePainter({
    required this.image,
    required this.imgW,
    required this.imgH,
    this.roi,
    this.dragStart,
    this.dragCurrent,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final src = Rect.fromLTWH(0, 0, imgW.toDouble(), imgH.toDouble());
    final dst = Rect.fromLTWH(0, 0, size.width, size.height);
    canvas.drawImageRect(image, src, dst, Paint()..filterQuality = FilterQuality.none);

    if (roi != null && roi!.length == 4) {
      final r = Rect.fromLTRB(
        (roi![0] / imgW) * size.width,
        (roi![1] / imgH) * size.height,
        ((roi![2] + 1) / imgW) * size.width,
        ((roi![3] + 1) / imgH) * size.height,
      );
      canvas.drawRect(
        r,
        Paint()
          ..color = const Color(0xFFFF8200)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2,
      );
    }

    if (dragStart != null && dragCurrent != null) {
      final r = Rect.fromPoints(dragStart!, dragCurrent!);
      canvas.drawRect(
        r,
        Paint()
          ..color = Colors.cyanAccent
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.5,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _IonImagePainter old) =>
      old.image != image || old.roi != roi || old.dragStart != dragStart || old.dragCurrent != dragCurrent;
}
