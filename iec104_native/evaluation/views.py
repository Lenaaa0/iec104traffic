"""Task-level views for dedicated synthetic PCAPs. These are not IEC rules."""
from collections import Counter, defaultdict
from .semantic import tcp_payload

VIEWS = ('bidirectional', 'full_bidirectional', 'server_i_only')


def _ordered_tcp(rows, complete):
    """Check the generator's ordered, lossless view. Do not apply to field traces."""
    if not rows:
        return False
    # Each row contains direction (0 = client), flags, seq, ack and payload length.
    if complete:
        if len(rows) < 6 or [(d, f) for d, f, *_ in rows[:3]] != [(0, 2), (1, 18), (0, 16)]:
            return False
        if rows[-1][1] != 16 or rows[-1][-1] or any(row[-1] for row in rows[:3]):
            return False
    next_seq = [None, None]
    last_ack = [None, None]
    fin = set()
    for i, (d, flags, seq, ack, length) in enumerate(rows):
        if flags & 4 or (flags & 2 and (not complete or i > 1)):
            return False
        if d in fin and (length or flags & 1):
            return False
        if next_seq[d] is not None and seq != next_seq[d]:
            return False
        if complete and i:
            if not flags & 16 or next_seq[1-d] is None:
                return False
            # Delayed ACKs are allowed, ACKs beyond observed data are not.
            if (next_seq[1-d] - ack) % 2**32 >= 2**31:
                return False
            if last_ack[d] is not None and (ack - last_ack[d]) % 2**32 >= 2**31:
                return False
            last_ack[d] = ack
        if flags & 1:
            fin.add(d)
        next_seq[d] = (seq + length + bool(flags & 2) + bool(flags & 1)) % 2**32
    return not complete or (len(fin) == 2 and last_ack == next_seq[::-1])


class CaptureView:
    def __init__(self, semantic, view):
        if view not in VIEWS:
            raise ValueError(f'traffic_view must be one of {VIEWS}')
        self.view = view
        self.flows = semantic['flows']
        self.ports = set(semantic['selection']['ports'])
        self.starts = {f['first_packet']: f['flow'] for f in self.flows}
        self.active = {}
        self.rows = defaultdict(list)
        self.messages = defaultdict(list)
        for message in semantic['messages']:
            self.messages[message['flow']].append(message)
        self.excluded = []

    def observe(self, index, packet):
        from scapy.all import IP, IPv6, TCP
        ip = packet.getlayer(IP) or packet.getlayer(IPv6)
        if ip is None or TCP not in ip:
            self.excluded.append(index)
            return
        tcp = ip[TCP]
        a, b = (ip.src, int(tcp.sport)), (ip.dst, int(tcp.dport))
        key = tuple(sorted((a, b)))
        if index in self.starts:
            self.active[key] = self.starts[index]
        if key not in self.active or (a[1] in self.ports) == (b[1] in self.ports):
            self.excluded.append(index)
            return
        self.rows[self.active[key]].append((index, int(a[1] in self.ports), int(tcp.flags),
                                            int(tcp.seq), int(tcp.ack), len(tcp_payload(ip, tcp))))

    def report(self):
        details = []
        for f in self.flows:
            flow = f['flow']
            rows = self.rows[flow]
            messages = self.messages[flow]
            kinds = Counter(m['kind'] for m in messages)
            directions = Counter(int(f['endpoints'][m['direction']][1] in self.ports) for m in messages)
            packet_dirs = Counter(row[1] for row in rows)
            complete = self.view == 'full_bidirectional'
            ordered = _ordered_tcp([r[1:] for r in rows], complete)
            valid = bool(kinds['I']) and len(rows) == f['packet_count']
            if self.view == 'server_i_only':
                framed = {i for m in messages if m['kind'] == 'I' for i in m['packet_numbers']}
                valid &= (ordered and kinds['I'] == len(messages) and not packet_dirs[0]
                          and all(i in framed and length and flags in (16, 24)
                                  for i, _, flags, _, _, length in rows))
            else:
                valid &= bool(directions[0] and directions[1])
                if complete:
                    valid &= ordered and f['tcp_start_observed'] and f['tcp_close_observed']
            details.append(dict(flow=flow, passed=bool(valid), from_service=packet_dirs[1],
                                to_service=packet_dirs[0], apdus_from_service=directions[1],
                                apdus_to_service=directions[0], kinds=dict(kinds),
                                ordered_tcp=ordered if self.view != 'bidirectional' else None))
        return dict(view=self.view, flows=details, excluded_or_ambiguous=len(self.excluded),
                    first_excluded_packets=self.excluded[:20],
                    passed=bool(details) and not self.excluded and all(f['passed'] for f in details))
