import argparse


class TrainOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        # DEP-Fuse evidence interaction modes.
        self.parser.add_argument('--shared_response_mode', dest='shared_response_mode',
                                 type=str, default='origin',
                                 choices=['origin', 'reverse', 'hybrid', 'adaptive', 'acr', 'none', 'drop_private'])
        self.parser.add_argument('--detail_response_mode', dest='detail_response_mode',
                                 type=str, default='adaptive',
                                 choices=['origin', 'reverse', 'hybrid', 'adaptive', 'acr', 'none', 'drop_private'])
        self.parser.add_argument('--de_alpha', dest='de_alpha', type=float, default=1.0,
                                 help='strength of complementary evidence selection')
        self.parser.add_argument('--acr_beta', dest='acr_beta', type=float, default=1.0,
                                 help='sensitivity of adaptive complementary rebalancing')
        self.parser.add_argument('--hybrid_lambda', type=float, default=0.5,
                                 help='fixed complementary branch weight when using hybrid mode')

        # test
        self.parser.add_argument('--ckpt_path', type=str, default='./depfuse.pth', help='Path to the DEP-Fuse pre-trained weights')
        self.parser.add_argument('--vi_path', type=str, default='./test_data/vi', help='Path to the Visible images')
        self.parser.add_argument('--ir_path', type=str, default='./test_data/ir', help='Path to the Infrared images')
        self.parser.add_argument('--out_path', type=str, default='./outputs', help='Path to save the Fusion results')
        
        
    def parse(self):
        self.opt = self.parser.parse_args()
        args = vars(self.opt)
        print('\n--- load options ---')
        for name, value in sorted(args.items()):
          print('%s: %s' % (str(name), str(value)))
        return self.opt
