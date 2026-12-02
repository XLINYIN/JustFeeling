"""JSON observation -> deterministic action; never connects to hardware."""
import argparse
import json
from pathlib import Path
from powder_agents import WeighingAgent, decode_action


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--checkpoint')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    obs = data['observation'] if isinstance(data, dict) else data
    action = WeighingAgent(args.checkpoint, args.device).act(obs)
    print(json.dumps(dict(action=action.tolist(), **decode_action(action)), allow_nan=False))


if __name__ == '__main__':
    main()
