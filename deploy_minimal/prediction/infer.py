"""Five measured probes -> FeelingResult.json, without connecting hardware."""
import argparse
import json
from pathlib import Path
from powder_agents import PerceptionAgent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'FeelingResult.json')
    p.add_argument('--checkpoint')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    if isinstance(data, dict):
        data = data.get('observations', data.get('history', data.get('features')))
    result = PerceptionAgent(args.checkpoint, args.device).predict(data)
    result['history'] = data
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
