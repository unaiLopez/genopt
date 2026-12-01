from setuptools import setup

with open('README.md') as f:
    long_description = f.read()

INSTALL_REQUIRES = [
    'numpy>=1.19',
    'pandas>=1.1.5',
]

VERSION = '0.10.0'

if __name__ == '__main__':
    setup(
        name='genopt',
        description='Genopt: optimization with genetic algorithms',
        long_description=long_description,
        version=VERSION,
        long_description_content_type='text/markdown',
        author='Unai Lopez Ansoleaga',
        author_email='unai19970315@gmail.com',
        url='https://github.com/unaiLopez/genopt',
        license='MIT',
        packages=['genopt'],
        include_package_data=True,
        install_requires=INSTALL_REQUIRES,
        python_requires='>=3.8',
        classifiers=[
            'Programming Language :: Python :: 3',
            'Programming Language :: Python :: 3.8',
            'Programming Language :: Python :: 3.9',
            'Programming Language :: Python :: 3.10',
            'Programming Language :: Python :: 3.11',
            'Programming Language :: Python :: 3.12',
            'Programming Language :: Python :: 3.13',
            'Operating System :: OS Independent',
        ],
    )
