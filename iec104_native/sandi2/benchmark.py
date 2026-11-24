from .generate import Generator,write
from .learn import OUT

def main():
    model=Generator()
    for stage in ['diversity','history','expanded']:
        model.select(stage)
        # Five independent connections, same per-connection budget and random seed across stages.
        write(model,[500]*5,927,OUT/(stage+'.pcap'),OUT/(stage+'.generated.json'),stage)
        print(stage,'complete',flush=True)
if __name__=='__main__':main()
