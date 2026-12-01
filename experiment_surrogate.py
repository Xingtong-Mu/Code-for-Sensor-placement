from pressure_layout import Study, parser

if __name__ == '__main__':
    p = parser('Validate the Matérn pressure surrogate at reference operating parameters.')
    p.add_argument('--tune',action='store_true')
    args = p.parse_args()
    Study(args.data,args.output).surrogate_experiment(args.tune)
