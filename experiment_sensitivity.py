from pressure_layout import Study, parser

if __name__ == '__main__':
    args = parser('Evaluate sensor count, ensemble parameters, noise, bias and channel loss.').parse_args()
    Study(args.data,args.output).sensitivity_experiment()
