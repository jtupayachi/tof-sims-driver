import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;

class IonImageData {
  final int width;
  final int height;
  final Uint32List counts;

  IonImageData({required this.width, required this.height, required this.counts});
}

class TofSimsApi {
  final String baseUrl;
  TofSimsApi({this.baseUrl = ''});

  Uri _uri(String path, [Map<String, String>? query]) {
    final base = Uri.base;
    if (baseUrl.isEmpty) {
      return base.replace(path: path, queryParameters: query);
    }
    return Uri.parse('$baseUrl$path').replace(queryParameters: query);
  }

  Future<Map<String, dynamic>> getConfig() async {
    final r = await http.get(_uri('/api/config'));
    return _decodeJson(r) as Map<String, dynamic>;
  }

  Future<List<Map<String, dynamic>>> getSamples() async {
    final r = await http.get(_uri('/api/samples'));
    final list = _decodeJson(r) as List<dynamic>;
    return list.cast<Map<String, dynamic>>();
  }

  Future<List<Map<String, dynamic>>> getTruePeaks(String sample) async {
    final r = await http.get(_uri('/api/truepeaks', {'sample': sample}));
    final list = _decodeJson(r) as List<dynamic>;
    return list.cast<Map<String, dynamic>>();
  }

  Future<List<Map<String, dynamic>>> getUserPeaks() async {
    final r = await http.get(_uri('/api/peaks'));
    final list = _decodeJson(r) as List<dynamic>;
    return list.cast<Map<String, dynamic>>();
  }

  Future<Map<String, dynamic>> addUserPeak(String name, double lo, double hi) async {
    final r = await http.post(
      _uri('/api/peaks'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'name': name, 'lo': lo, 'hi': hi}),
    );
    return _decodeJson(r) as Map<String, dynamic>;
  }

  Future<void> deleteUserPeak(int id) async {
    final r = await http.delete(_uri('/api/peaks', {'id': '$id'}));
    _decodeJson(r);
  }

  Future<Map<String, dynamic>> getSpectrum(
    String sample, {
    double bin = 0.05,
    double mass = 900,
    List<int>? roi,
    bool stored = false,
  }) async {
    final q = <String, String>{
      'sample': sample,
      'bin': '$bin',
      'mass': '$mass',
    };
    if (roi != null && roi.length == 4) {
      q['x0'] = '${roi[0]}';
      q['y0'] = '${roi[1]}';
      q['x1'] = '${roi[2]}';
      q['y1'] = '${roi[3]}';
    } else if (stored) {
      q['source'] = 'stored';
    }
    final r = await http.get(_uri('/api/spectrum', q));
    return _decodeJson(r) as Map<String, dynamic>;
  }

  Future<IonImageData> getImage(String sample, {double? lo, double? hi}) async {
    final q = <String, String>{'sample': sample};
    if (lo != null && hi != null) {
      q['lo'] = '$lo';
      q['hi'] = '$hi';
    } else {
      q['all'] = '1';
    }
    final r = await http.get(_uri('/api/image', q));
    if (r.statusCode >= 400) {
      throw Exception('Image error (${r.statusCode}): ${r.body}');
    }
    final w = int.parse(r.headers['x-w'] ?? '0');
    final h = int.parse(r.headers['x-h'] ?? '0');
    final bytes = r.bodyBytes;
    final counts = bytes.buffer.asUint32List(bytes.offsetInBytes, bytes.lengthInBytes ~/ 4);
    return IonImageData(width: w, height: h, counts: counts);
  }

  Future<Map<String, dynamic>> runPca(Map<String, dynamic> payload) async {
    final r = await http.post(
      _uri('/api/pca'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(payload),
    );
    return _decodeJson(r) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> tunePca(Map<String, dynamic> payload) async {
    final r = await http.post(
      _uri('/api/pca/tune'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(payload),
    );
    return _decodeJson(r) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> runAutoencoder(Map<String, dynamic> payload) async {
    final r = await http.post(
      _uri('/api/autoencoder'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode(payload),
    );
    return _decodeJson(r) as Map<String, dynamic>;
  }

  Future<void> deleteUploadedSample(String sample) async {
    final r = await http.delete(_uri('/api/upload', {'sample': sample}));
    _decodeJson(r);
  }

  Future<List<Map<String, dynamic>>> getUploadStatus() async {
    final r = await http.get(_uri('/api/upload/status'));
    final list = _decodeJson(r) as List<dynamic>;
    return list.cast<Map<String, dynamic>>();
  }

  Future<Map<String, dynamic>> uploadFile(
    String filename,
    Uint8List bytes, {
    String label = '',
    String polarity = 'auto',
  }) async {
    final r = await http.post(
      _uri('/api/upload', {'filename': filename, 'label': label, 'polarity': polarity}),
      headers: {'Content-Type': 'application/octet-stream'},
      body: bytes,
    );
    if (r.statusCode == 409) {
      final data = jsonDecode(r.body);
      return {
        'filename': filename,
        'status': 'skipped',
        'message': (data is Map ? data['error'] : null) ?? 'already on server',
      };
    }
    return _decodeJson(r) as Map<String, dynamic>;
  }

  dynamic _decodeJson(http.Response r) {
    final data = jsonDecode(r.body);
    if (r.statusCode >= 400) {
      if (data is Map && data['error'] != null) {
        throw Exception(data['error'].toString());
      }
      throw Exception('HTTP ${r.statusCode}: ${r.body}');
    }
    return data;
  }
}
