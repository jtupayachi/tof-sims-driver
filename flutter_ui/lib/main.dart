import 'dart:ui_web' as ui_web;
import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

void main() {
  ui_web.platformViewRegistry.registerViewFactory(
    'tofsims-app-view',
    (int viewId) {
      final iframe = web.document.createElement('iframe') as web.HTMLIFrameElement;
      iframe.src = '/app.html${web.window.location.search}';
      iframe.style
        ..border = 'none'
        ..width = '100%'
        ..height = '100%';
      return iframe;
    },
  );
  runApp(const TofSimsFlutterShell());
}

class TofSimsFlutterShell extends StatelessWidget {
  const TofSimsFlutterShell({super.key});

  @override
  Widget build(BuildContext context) {
    return const MaterialApp(
      title: 'ToF-SIMS Driver',
      debugShowCheckedModeBanner: false,
      home: Scaffold(
        body: SizedBox.expand(
          child: HtmlElementView(viewType: 'tofsims-app-view'),
        ),
      ),
    );
  }
}
