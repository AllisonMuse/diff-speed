{
  'targets': [
    {
      'target_name': 'diff-native',
      'sources': ['diff.cc'],
      'cflags_cc': ['-O3', '-march=x86-64-v2', '-std=c++17'],
      'xcode_settings': {
        'OTHER_CPLUSPLUSFLAGS': ['-O3', '-march=x86-64-v2', '-std=c++17'],
      },
      'msvs_settings': {
        'VCCLCompilerTool': {
          'Optimization': 3,
          'AdditionalOptions': ['/arch:AVX'],
        },
      },
      'defines': ['NAPI_DISABLE_CPP_EXCEPTIONS'],
    }
  ]
}
